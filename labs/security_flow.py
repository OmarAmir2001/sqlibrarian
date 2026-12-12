# labs/security_flow.py
"""Who may see and do what, checked through the running API. No model server needed.

uv run python -m labs.security_flow
"""

import psycopg

from labs.helpers import check, client, login, reachable, summary
from sqlibrarian.core.config import get_settings

if __name__ == "__main__":
    s, results = get_settings(), []
    with psycopg.connect(s.records_dsn) as db:  # the owner: to know the right answers
        student = db.execute("SELECT min(student_id) FROM students").fetchone()[0]
        ta, advisees = db.execute(
            "SELECT advisor_ta_id, array_agg(student_id) FROM students"
            " GROUP BY advisor_ta_id ORDER BY count(*) DESC LIMIT 1"
        ).fetchone()
    with client() as http:
        reachable(http)
        health = http.get("/health").json()
        results.append(check("1. /health: both databases reachable", health["status"] == "ok"))

        # 2. Logging in: the same answer for an unknown user and a wrong password
        unknown = http.post("/auth/login", json={"username": "nobody", "password": "x"})
        wrong = http.post("/auth/login", json={"username": str(student), "password": "x"})
        results.append(
            check(
                "2. unknown user and wrong password: both 401",
                unknown.status_code == wrong.status_code == 401,
            )
        )
        results.append(check("2. ...with the same message", unknown.json() == wrong.json()))

        # 3. Every error has one shape, and never echoes what was typed
        bad = http.post("/auth/login", json={"username": "", "password": "my-secret-123"})
        body = bad.json()
        results.append(
            check(
                "3. validation error: 422 in the one error shape",
                bad.status_code == 422 and "error" in body,
            )
        )
        results.append(check("3. ...without echoing the password", "my-secret-123" not in bad.text))

        # 4. No token, no answers
        results.append(
            check(
                "4. /ask without logging in: 401",
                http.post("/ask", json={"question": "my gpa"}).status_code == 401,
            )
        )

        # 5. Students can't review plans; a TA sees only their own advisees' plans
        as_student = login(http, str(student))
        results.append(
            check(
                "5. a student asking for pending plans: 403",
                http.get("/plans/pending", headers=as_student).status_code == 403,
            )
        )
        plans = http.get("/plans/pending", headers=login(http, f"ta{ta}")).json()
        results.append(
            check(
                f"5. ta{ta} sees only their advisees' plans ({len(plans)} pending)",
                all(p["student_id"] in advisees for p in plans),
            )
        )
    summary(results)
