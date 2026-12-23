"""Flask website: pages only. All numbers come from app/data.py."""
from flask import Flask, render_template, request

from app import chat, data


def create_app():
    app = Flask(__name__)

    @app.route("/")
    def home():
        return render_template("home.html")

    @app.route("/overview")
    def overview():
        return render_template("charts.html", title="Job Market Overview", **data.overview())

    @app.route("/skills")
    def skills():
        return render_template("charts.html", title="Skill Demand", **data.skill_demand())

    @app.route("/salary")
    def salary():
        return render_template("charts.html", title="Salary Analysis", **data.salary())

    @app.route("/prediction")
    def prediction():
        return render_template("prediction.html", **data.prediction(request.args.get("skill")))

    @app.route("/career")
    def career():
        return render_template("career.html", **data.career(
            request.args.get("role"), request.args.get("have", "")))

    @app.route("/chat")
    def chat_page():
        return render_template("chat.html", question=request.args.get("q", ""))

    @app.post("/api/chat")
    def chat_api():
        body = request.get_json(silent=True) or {}
        question = str(body.get("question", "")).strip()
        if not question:
            return {"error": "Type a question first."}, 400
        return {"answer": chat.ask(question, body.get("history") or [])}

    @app.route("/about")
    def about():
        return render_template("about.html")

    return app
