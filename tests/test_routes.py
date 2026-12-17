import re

from app.models import IntubationRecord

ASSESSMENT = {"age": "62", "sex": "M", "weight": "95", "height": "175", "asa": "2", "emergency": "0",
              "dii": "3,5", "dtm": "5.8", "mallampati": "3", "neck_movement": "1",
              "can_prognath": "0", "history_difficult": "0"}


def test_pages_respond(client):
    for url in ("/", "/predict", "/analytics", "/blog", "/dashboard"):
        assert client.get(url).status_code == 200, url
    assert client.get("/seed-db-secret-key-12345").status_code == 404


def test_learn_pages_respond(client):
    from app.routes import LEARN_POSTS
    for p in LEARN_POSTS:
        assert client.get(f"/blog/{p['slug']}").status_code == 200, p["slug"]
    assert client.get("/blog/non-esiste").status_code == 404


def test_register_then_login(client):
    data = {"name": "Nuovo", "email": "nuovo@example.org", "password": "segreta1", "password2": "segreta1"}
    assert client.post("/register", data=data).status_code == 302
    body = client.post("/register", data=data).get_data(as_text=True)
    assert "already registered" in body
    resp = client.post("/login", data={"email": "nuovo@example.org", "password": "segreta1"})
    assert resp.status_code == 302


def test_predict_shows_model_and_egri(client):
    body = client.post("/predict", data=ASSESSMENT).get_data(as_text=True)
    # 1 (mouth) + 2 (TMD) + 2 (Mallampati III) + 1 (neck) + 1 (prognath) + 1 (weight) + 0 = 8
    assert "8 / 12" in body
    assert "Statistical model" in body


def test_predict_requires_age_and_weight(client):
    body = client.post("/predict", data={"age": "", "weight": ""}).get_data(as_text=True)
    assert "Age and weight are required." in body


def test_save_pending_then_complete(app, logged_in):
    logged_in.post("/predict", data={**ASSESSMENT, "action": "save"})
    rec = IntubationRecord.query.one()
    assert rec.alganzouri == 8 and rec.dii == 3.5 and rec.difficult_binary is None
    assert rec.predicted_proba is not None and rec.model_version

    logged_in.post(f"/case/{rec.id}/complete", data={"cormack": "3", "cormack_device": "DL", "success": "1"})
    rec = IntubationRecord.query.one()
    assert rec.difficult_binary is True and rec.cormack_device == "DL"


def test_empty_fields_stay_none(app, logged_in):
    logged_in.post("/predict", data={"age": "40", "weight": "70", "action": "save"})
    rec = IntubationRecord.query.one()
    assert rec.height is None and rec.dtm is None and rec.alganzouri is None


def test_new_case_with_outcome(app, logged_in):
    logged_in.post("/case/new", data={**ASSESSMENT, "cormack": "1", "success": "1"})
    rec = IntubationRecord.query.one()
    assert rec.difficult_binary is False and rec.success is True


def test_public_mode_closes_signup_and_serves_assets():
    from app import create_app
    from tests.conftest import TestConfig

    class PublicConfig(TestConfig):
        ALLOW_REGISTRATION = False
    c = create_app(PublicConfig).test_client()
    assert c.get("/register").status_code == 302
    home = c.get("/").get_data(as_text=True)
    assert "Sign up" not in home and "/assets/logo.svg?v=" in home
    assert c.get("/assets/logo.svg").status_code == 200


def test_admin_creates_user(app, logged_in):
    from app import db
    from app.models import User
    data = {"name": "Nuova", "email": "Nuova@Example.org", "password": "temporanea1"}
    assert logged_in.get("/users").status_code == 403          # clinician: no access
    User.query.filter_by(email="clinico@example.org").first().is_admin = True
    db.session.commit()
    assert logged_in.post("/users", data=data).status_code == 302
    assert User.query.filter_by(email="nuova@example.org").first().check_password("temporanea1")
    assert "already exists" in logged_in.post("/users", data=data).get_data(as_text=True)


def test_questionable_history_counts_half(client):
    from app.inference import active_model
    if "history_difficult" not in (active_model() or {}).get("features", []):
        return  # only the v2 model has the 0 / 0.5 / 1 coding
    page = lambda h: client.post("/predict", data={**ASSESSMENT, "history_difficult": h}).get_data(as_text=True)
    body = page("1")
    assert "counted as half of a" in body and "Not given: History" not in body
    risk = lambda b: float(re.search(r'result-number">([\d.]+)%', b).group(1))
    no, q, d = risk(page("0")), risk(body), risk(page("2"))
    assert no < q < d


def test_pages_do_not_name_the_data_authors(client):
    # SPEC §12: the thyroid-surgery data are cited only as a numbered reference
    from app.routes import LEARN_POSTS
    for url in ["/", "/predict", "/analytics"] + [f"/blog/{p['slug']}" for p in LEARN_POSTS]:
        body = client.get(url).get_data(as_text=True)
        assert "Padova" not in body, url
        text = body.split('class="refs"')[0]  # the reference list itself may carry the citation
        assert "Cassai" not in text, url


def test_definite_history_forces_plan_b_outside_the_model(client):
    calm = {**ASSESSMENT, "dii": "5", "dtm": "8", "mallampati": "1", "neck_movement": "0", "can_prognath": "1",
            "weight": "70"}
    body = client.post("/predict", data={**calm, "history_difficult": "2"}).get_data(as_text=True)
    assert "Clinical alert" in body and "prepare plan B" in body
    body = client.post("/predict", data={**calm, "history_difficult": "0"}).get_data(as_text=True)
    assert "Clinical alert" not in body and "Below threshold" in body


def test_alert_does_not_change_the_saved_probability(app, logged_in):
    from app.inference import active_model, predict
    from types import SimpleNamespace
    logged_in.post("/predict", data={**ASSESSMENT, "history_difficult": "2", "action": "save"})
    rec = IntubationRecord.query.order_by(IntubationRecord.id.desc()).first()
    assert rec.history_difficult == 2
    assert abs(rec.predicted_proba - predict(rec, active_model())[0]) < 1e-9
