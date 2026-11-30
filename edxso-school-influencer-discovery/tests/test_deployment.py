"""
test_deployment.py
==================
Tests for deployment readiness: environment configuration wiring,
TF-IDF fallback similarity consistency, empty/NaN edge cases, and
feedback persistence overrides.
"""

import os
import pytest
import numpy as np

import config
import embedding_engine
from data_loader import load_feedback, save_feedback
from explanations import generate_explanation


def test_config_defaults_and_env_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("DEFAULT_TOP_K", "35")
    monkeypatch.setenv("APP_ACCESS_CODE", "secret-token")
    custom_data = tmp_path / "custom.csv"
    custom_data.write_text("id\n", encoding="utf-8")
    monkeypatch.setenv("DATA_PATH", str(custom_data))

    settings = config.get_settings()
    assert settings["app_env"] == "production"
    assert settings["default_top_k"] == 35
    assert settings["app_access_code"] == "secret-token"
    assert settings["data_path"] == str(custom_data)

    monkeypatch.setenv("DEFAULT_TOP_K", "not_a_number")
    assert config.get_settings()["default_top_k"] == 20


def test_tfidf_fallback_similarity_no_shape_mismatch(monkeypatch):
    monkeypatch.setattr(embedding_engine, "_FALLBACK_MODE", True)

    ref_text = "Former school principal advising multiple K-12 schools on curriculum leadership."
    cand_texts = [
        "Principal of CBSE school with 20 years leadership experience.",
        "Software engineer building backend microservices in Go.",
        "Education consultant advising school owners and trust boards.",
    ]

    sims = embedding_engine.calculate_similarity(ref_text, cand_texts)
    assert isinstance(sims, np.ndarray)
    assert sims.shape == (3,)
    assert (sims >= 0.0).all() and (sims <= 1.0).all()
    assert sims[0] > sims[1]
    assert sims[2] > sims[1]

    # Stopword-only edge case should return zeros cleanly instead of raising
    empty_sims = embedding_engine.calculate_similarity("the and or", ["is of to", "a an"])
    assert empty_sims.shape == (2,)
    assert np.allclose(empty_sims, 0.0)

    status = embedding_engine.get_engine_status()
    assert status["fallback_active"] is True
    assert status["mode"] == "TF-IDF Fallback"


def test_explanations_handles_nan_experience():
    ref_analysis = {
        "name": "Ref User",
        "role_family": "School Leadership",
        "experience_years": 18,
        "school_ecosystem_tags": ["principal"],
        "location": "Delhi NCR",
    }
    candidate = {
        "name": "Cand User",
        "role_family": "School Leadership",
        "experience_years": float("nan"),
        "parsed_tags": ["principal"],
        "multi_school_bool": None,
        "decision_maker_bool": False,
        "location": "Delhi",
        "source_url": "https://example.com/profile",
        "contributions": {"semantic": 40.0},
        "total_score": 78.5,
    }
    exp = generate_explanation(ref_analysis, candidate)
    cand_col = exp["comparison_matrix"]["Candidate (Cand User)"]
    assert "nan" not in cand_col[1].lower()
    assert cand_col[1] == "Verified Years"


def test_feedback_env_override_and_empty_file(monkeypatch, tmp_path):
    fb_path = tmp_path / "feedback_empty.csv"
    fb_path.write_text("", encoding="utf-8")
    monkeypatch.setenv("FEEDBACK_PATH", str(fb_path))

    empty_df = load_feedback()
    assert empty_df.empty

    save_feedback("P099", "Test Educator", "Relevant", "Env path test")
    loaded_df = load_feedback()
    assert len(loaded_df) == 1
    assert loaded_df.iloc[0]["candidate_id"] == "P099"
