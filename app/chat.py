"""Rule-based chatbot. It recognises the question type and answers from our database."""
import re
from functools import lru_cache

from app import data
from src.analyze import salary_by_role, skill_gap, top_skills

HELP = """I can answer questions like:
- Which skills are required for a Data Analyst?
- What skills am I missing for Data Engineer? I know python, excel
- Make me a learning roadmap for Data Scientist
- What is used with Python?
- Top programming languages / databases / frameworks
- What are the emerging skills?
- Will demand for python grow?
- What is the salary of a Data Engineer?"""

CATEGORY_WORDS = {"programming": "programming", "language": "programming",
                  "database": "database", "framework": "framework"}


@lru_cache(maxsize=1)
def known_skills():
    return frozenset(data.query("SELECT DISTINCT skill FROM job_skills")["skill"])


def find_role(text):
    """Longest role name in the text, so "Senior Data Analyst" beats "Data Analyst"."""
    text = text.lower().replace("ml engineer", "machine learning engineer")
    found = [r for r in data.roles() if r.lower() in text]
    return max(found, key=len) if found else None


def mentioned_skills(text):
    text = text.lower()
    for role in data.roles():
        text = text.replace(role.lower(), " ")
    # one-letter and everyday-word skills are only trusted after "I know" (see my_skills)
    skills = known_skills() - {"c", "r", "go", "word"}
    return sorted(s for s in skills
                  if re.search(rf"(?<![\w+#.-]){re.escape(s)}(?![\w+#]|\.\w)", text))


def my_skills(text):
    """Skills listed after "I know" or "I have"."""
    match = re.search(r"\b(?:i(?: already)? (?:know|have)|my skills are)\b:?(.*)",
                      text, re.IGNORECASE | re.DOTALL)
    if not match:
        return []
    parts = re.split(r",|\band\b|\.\s|\?", match.group(1).lower())
    return sorted({p.strip(" .!") for p in parts} & known_skills())


def listing(df):
    return "\n".join(f"{i}. {s} ({p}% of postings)"
                     for i, (s, p) in enumerate(zip(df["skill"], df["percent"]), 1))


def gap_answer(role, have, roadmap):
    con = data.connect()
    got, missing = skill_gap(con, role, have)
    con.close()
    lines = [f"Target role: {role}", f"You already have: {', '.join(got) or 'none listed'}"]
    if not missing:
        lines.append("You have all of the most requested skills.")
    elif roadmap:
        lines.append("Roadmap, ordered by demand (not by difficulty):")
        lines += [f"Step {i}: learn {s}, then build one small project with it."
                  for i, s in enumerate(missing[:6], 1)]
    else:
        lines.append(f"Missing: {', '.join(missing)}")
    return "\n".join(lines)


def forecast_answer(skills):
    forecast = data.prediction()
    if not forecast["ready"]:
        return "No forecast yet. Run download_hn and forecast first."
    rows = {r["skill"]: r for r in forecast["rows"]}
    lines = []
    for skill in skills:
        if skill not in rows:
            lines.append(f"{skill}: no forecast available.")
            continue
        r = rows[skill]
        trust = ("Its test error beat the simple baseline."
                 if r["test_mae"] < r["baseline_mae"]
                 else "This is weak: it did not beat the simple baseline.")
        lines.append(f"{skill}: {r['current']:.1f}% of posts in the last 12 months of data, "
                     f"estimated {r['predicted']:.1f}% for {forecast['target']}. {trust}")
    return "\n".join(lines)


def related_answer(skill):
    df = data.query(
        """SELECT b.skill, COUNT(*) n FROM job_skills a JOIN job_skills b
           ON a.job_id = b.job_id AND b.skill != a.skill
           WHERE a.skill = ? GROUP BY b.skill ORDER BY n DESC LIMIT 8""", (skill,))
    total = data.query("SELECT COUNT(*) n FROM job_skills WHERE skill = ?", (skill,))["n"][0]
    lines = [f"{s} ({100 * n / total:.0f}%)" for s, n in zip(df["skill"], df["n"])]
    return f"Jobs asking for {skill} also ask for:\n" + "\n".join(lines)


def ask(question, history=()):
    text = question[:1000].lower()
    role = find_role(text)
    skills = mentioned_skills(text)
    if not role:  # follow-up question: reuse the last role the user named
        for message in reversed(list(history)):
            if isinstance(message, dict) and message.get("role") == "user":
                role = find_role(str(message.get("content", "")))
                if role:
                    break

    if "emerging" in text or "rising" in text:
        forecast = data.prediction()
        rising = ", ".join(s for s, _ in forecast["emerging"]) if forecast["ready"] else ""
        return ("Current skills are the ones requested most now. Emerging skills are those "
                "whose share is growing.\n"
                f"Rising in the past data: {rising or 'not available'}")
    if re.search(r"\b(future|predict\w*|forecast|grow\w*)\b", text):
        return forecast_answer(skills) if skills else "Name a skill, for example: python."
    if re.search(r"\bsalar(?:y|ies)\b|\bpay\b|\bearn", text):
        con = data.connect()
        table = salary_by_role(con)
        con.close()
        if role not in table.index:
            return "Name a role that has enough salary data, for example: Data Engineer."
        row = table.loc[role]
        return (f"Median yearly salary for {role}: USD {row['median_usd']:,.0f}, "
                f"from {int(row['postings']):,} postings that state one.")
    if "full stack" in text:
        return "The data has no Full Stack Developer role. Try asking about Software Engineer."
    if re.search(r"missing|gap|roadmap|should i learn|learn next", text):
        if not role:
            return "Which role? For example: " + ", ".join(data.roles()[:5])
        return gap_answer(role, my_skills(question), "missing" not in text and "gap" not in text)
    for word, category in CATEGORY_WORDS.items():
        if word in text and not role:
            con = data.connect()
            df = top_skills(con, category=category)
            con.close()
            return f"Top {category} skills:\n{listing(df)}"
    if role:
        con = data.connect()
        df = top_skills(con, role=role)
        con.close()
        return f"Most requested skills for {role}:\n{listing(df)}"
    if skills:
        return related_answer(skills[0])
    if "skill" in text:
        con = data.connect()
        df = top_skills(con)
        con.close()
        return f"Most requested skills overall:\n{listing(df)}"
    return HELP
