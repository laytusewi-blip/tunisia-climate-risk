import pytest

from risk_model import ClimateRiskModel, PremiumCalculator


def test_model_training_and_prediction():
    model = ClimateRiskModel(model_type="random_forest")
    metrics = model.train_model()

    assert 0.0 <= metrics["r2"] <= 1.0
    assert metrics["mae"] >= 0.0
    assert metrics["rmse"] >= 0.0

    loss = model.predict_loss(
        {
            "property_value": 400000,
            "building_age": 15,
            "elevation": 35,
            "distance_to_coast": 4,
            "flood_zone": "High",
            "wildfire_zone": "Medium",
        }
    )
    assert loss >= 0.0


def test_risk_scores_bounded():
    model = ClimateRiskModel(model_type="random_forest")
    scores = model.calculate_risk_scores(
        {
            "elevation": 10,
            "building_age": 40,
            "coastal": True,
            "latitude": 36.8,
            "flood_zone": "High",
            "wildfire_zone": "High",
        }
    )
    for key, val in scores.items():
        assert 0.0 <= val <= 100.0, f"{key} out of bounds: {val}"


def test_invalid_area_raises():
    model = ClimateRiskModel(model_type="random_forest")
    with pytest.raises(ValueError):
        model.prepare_features({"area_km2": 0})


def test_premium_calculator():
    calc = PremiumCalculator()
    scores = {"composite": 50.0}
    res = calc.calculate_premium(property_value=300000, risk_scores=scores, building_age=20)
    assert res["adjusted_annual"] > res["base_annual"]
    assert pytest.approx(res["monthly"]) == res["adjusted_annual"] / 12.0
