from app.config import Settings


def test_default_model_is_gemini_35_flash():
    settings = Settings(_env_file=None)
    assert settings.gemini_model == "gemini-3.5-flash"
