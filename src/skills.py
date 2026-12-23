"""Skill categories, and skill extraction from free text (NLP, rule based)."""
import re

CATEGORIES = {
    "programming": ["python", "sql", "r", "java", "javascript", "typescript", "c", "c++",
                    "c#", "go", "scala", "php", "ruby", "rust", "swift", "kotlin", "sas", "matlab"],
    "framework": ["spark", "hadoop", "tensorflow", "pytorch", "scikit-learn", "pandas", "numpy",
                  "react", "angular", "node.js", "django", "flask", "spring", "airflow", "kafka"],
    "database": ["mysql", "postgresql", "sql server", "mongodb", "oracle", "snowflake",
                 "redshift", "bigquery", "cassandra", "redis", "elasticsearch", "dynamodb"],
    "cloud_devops": ["aws", "azure", "gcp", "docker", "kubernetes", "terraform", "git",
                     "jenkins", "linux", "databricks"],
    "analytics_tool": ["excel", "tableau", "power bi", "looker", "qlik"],
    "soft": ["communication", "teamwork", "leadership", "problem solving",
             "time management", "critical thinking"],
}
CATEGORY_OF = {skill: cat for cat, skills in CATEGORIES.items() for skill in skills}

# "c", "r" and "go" are also ordinary letters or words, so they need special patterns.
SPECIAL = {
    "c": r"(?<![\w+#&/-])C(?=\s*[,/]\s*C\+\+)",
    "r": r"(?<![\w&/-])R(?=\s*(?:,|\)|programming))",
    "go": r"(?i:\bgolang\b)|\bGo(?=\s*[,/)])",
}
ALIASES = {
    "postgresql": ["postgres"], "javascript": ["js"], "kubernetes": ["k8s"],
    "node.js": ["nodejs"], "react": ["react.js", "reactjs"], "gcp": ["google cloud"],
    "problem solving": ["problem-solving"], "teamwork": ["team player"],
}


def _pattern(skill):
    if skill in SPECIAL:
        return re.compile(SPECIAL[skill])
    names = "|".join(re.escape(n) for n in [skill] + ALIASES.get(skill, []))
    # not glued to other letters, so "java" does not match inside "javascript"
    return re.compile(rf"(?<![\w.+#-])(?:{names})(?![\w+#]|\.\w|-script)", re.IGNORECASE)


PATTERNS = {skill: _pattern(skill) for skill in CATEGORY_OF}


def extract_skills(text):
    """Return the sorted list of known skills mentioned in the text."""
    if not isinstance(text, str):
        return []
    return sorted(skill for skill, pattern in PATTERNS.items() if pattern.search(text))
