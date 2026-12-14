"""Climate Risk and Insurance Underwriting Model Module."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
import xgboost as xgb

ZONE_SEVERITY_MAP = {"Low": 0, "Medium": 1, "High": 2}
WILDFIRE_ZONE_POINTS = {"Low": 0, "Medium": 25, "High": 45}
FLOOD_ZONE_POINTS = {"Low": 0, "Medium": 20, "High": 40}


class ClimateRiskModel:
    """Predicts expected property loss and computes composite hazard scores."""

    def __init__(self, model_type: str = "xgboost", random_state: int = 42):
        if model_type not in {"xgboost", "random_forest"}:
            raise ValueError(f"Unsupported model_type: {model_type}")
        self.model_type = model_type
        self.random_state = random_state
        self.model = None
        self.feature_names: list[str] | None = None
        self.is_trained = False

    def prepare_features(self, data: dict) -> pd.DataFrame:
        area_km2 = float(data.get("area_km2", 10.0))
        if area_km2 <= 0:
            raise ValueError("area_km2 must be greater than 0")

        population = float(data.get("population", 50000.0))
        flood_zone = data.get("flood_zone", "Medium")
        wildfire_zone = data.get("wildfire_zone", "Medium")
        hurricane_exposure = data.get("hurricane_exposure", "Low")

        features = pd.DataFrame(
            {
                "property_value": [float(data.get("property_value", 300000.0))],
                "building_age": [float(data.get("building_age", 15.0))],
                "elevation": [float(data.get("elevation", 50.0))],
                "distance_to_coast": [float(data.get("distance_to_coast", 10.0))],
                "latitude": [float(data.get("latitude", 36.8))],
                "longitude": [float(data.get("longitude", 10.2))],
                "coastal": [1 if data.get("coastal", False) else 0],
                "population_density": [population / area_km2],
                "avg_annual_temp": [float(data.get("avg_annual_temp", 20.0))],
                "avg_annual_precip": [float(data.get("avg_annual_precip", 500.0))],
                "extreme_heat_days": [float(data.get("extreme_heat_days", 30.0))],
                "heavy_rainfall_days": [float(data.get("heavy_rainfall_days", 15.0))],
                "flood_zone": [ZONE_SEVERITY_MAP.get(flood_zone, 1)],
                "wildfire_zone": [ZONE_SEVERITY_MAP.get(wildfire_zone, 1)],
                "hurricane_exposure": [1 if hurricane_exposure == "High" else 0],
            }
        )
        return features

    def generate_synthetic_training_data(
        self, n_samples: int = 1000
    ) -> tuple[pd.DataFrame, pd.Series, dict]:
        rng = np.random.default_rng(self.random_state)
        data = {
            "property_value": rng.uniform(100000, 2000000, n_samples),
            "building_age": rng.integers(0, 100, n_samples),
            "elevation": rng.uniform(0, 500, n_samples),
            "distance_to_coast": rng.uniform(0, 150, n_samples),
            "latitude": rng.uniform(33.0, 37.5, n_samples),
            "longitude": rng.uniform(8.0, 11.5, n_samples),
            "coastal": rng.choice([0, 1], n_samples, p=[0.4, 0.6]),
            "population_density": rng.uniform(100, 10000, n_samples),
            "avg_annual_temp": rng.uniform(15, 28, n_samples),
            "avg_annual_precip": rng.uniform(200, 800, n_samples),
            "extreme_heat_days": rng.integers(10, 80, n_samples),
            "heavy_rainfall_days": rng.integers(5, 40, n_samples),
            "flood_zone": rng.choice([0, 1, 2], n_samples, p=[0.3, 0.4, 0.3]),
            "wildfire_zone": rng.choice([0, 1, 2], n_samples, p=[0.4, 0.4, 0.2]),
            "hurricane_exposure": rng.choice([0, 1], n_samples, p=[0.5, 0.5]),
        }
        X = pd.DataFrame(data)
        severity_sum = X["flood_zone"] + X["wildfire_zone"] + X["hurricane_exposure"]
        y_total = pd.Series(
            X["property_value"]
            * 0.0003
            * severity_sum
            * rng.uniform(0.8, 1.2, n_samples),
            name="expected_loss",
        )
        return X, y_total, {}

    def train_model(
        self, X: pd.DataFrame | None = None, y: pd.Series | None = None
    ) -> dict[str, float]:
        if X is None or y is None:
            X, y, _ = self.generate_synthetic_training_data()
        self.feature_names = list(X.columns)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=self.random_state
        )

        if self.model_type == "xgboost":
            self.model = xgb.XGBRegressor(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=self.random_state,
            )
        else:
            self.model = RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                random_state=self.random_state,
            )

        self.model.fit(X_train, y_train)
        y_pred = self.model.predict(X_test)
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        metrics = {
            "mae": float(mean_absolute_error(y_test, y_pred)),
            "rmse": rmse,
            "r2": float(r2_score(y_test, y_pred)),
        }
        self.is_trained = True
        return metrics

    def predict_loss(self, features_dict: dict) -> float:
        if not self.is_trained or self.model is None:
            self.train_model()
        features = self.prepare_features(features_dict)
        if self.feature_names:
            features = features[self.feature_names]
        pred = float(self.model.predict(features)[0])
        return max(0.0, pred)

    def calculate_risk_scores(self, features_dict: dict) -> dict[str, float]:
        elevation = float(features_dict.get("elevation", 50.0))
        building_age = max(0.0, float(features_dict.get("building_age", 15.0)))
        coastal = bool(features_dict.get("coastal", False))
        latitude = float(features_dict.get("latitude", 36.8))
        flood_zone = features_dict.get("flood_zone", "Medium")
        wildfire_zone = features_dict.get("wildfire_zone", "Medium")

        coastal_factor = 40.0 if coastal else 0.0
        elevation_factor = max(0.0, (100.0 - elevation) * 0.6)
        flood_zone_factor = float(FLOOD_ZONE_POINTS.get(flood_zone, 20))
        age_factor = min(30.0, building_age * 0.3)

        flood_risk = min(
            100.0, coastal_factor + elevation_factor + flood_zone_factor + age_factor * 0.3
        )

        inland_factor = 30.0 if not coastal else 0.0
        vegetation_factor = 25.0 if latitude > 35.5 else 10.0
        wildfire_zone_factor = float(WILDFIRE_ZONE_POINTS.get(wildfire_zone, 25))
        wildfire_risk = min(
            100.0,
            inland_factor + vegetation_factor + wildfire_zone_factor + age_factor * 0.25,
        )

        storm_base = 70.0 if coastal else 10.0
        hurricane_risk = min(
            100.0,
            max(0.0, storm_base * (1.0 + (37.0 - latitude) * 0.05)) + age_factor * 0.3,
        )
        drought_risk = min(100.0, 30.0 + max(0.0, (36.0 - latitude) * 8.0))

        composite_risk = (
            flood_risk * 0.35
            + wildfire_risk * 0.25
            + hurricane_risk * 0.25
            + drought_risk * 0.15
        )

        return {
            "flood": float(flood_risk),
            "wildfire": float(wildfire_risk),
            "hurricane": float(hurricane_risk),
            "drought": float(drought_risk),
            "composite": float(composite_risk),
        }


class PremiumCalculator:
    """Computes risk-adjusted insurance premiums and mitigation ROI."""

    def __init__(self, base_rate: float = 0.003):
        if base_rate <= 0:
            raise ValueError("base_rate must be greater than 0")
        self.base_rate = base_rate

    def calculate_premium(
        self, property_value: float, risk_scores: dict[str, float], building_age: float
    ) -> dict[str, float]:
        if property_value <= 0:
            raise ValueError("property_value must be greater than 0")

        composite_risk = float(risk_scores.get("composite", 50.0))
        risk_multiplier = 1.0 + (composite_risk / 100.0) * 2.0
        age_multiplier = 1.0 + (max(0.0, building_age) / 100.0) * 0.5
        base_premium = float(property_value) * self.base_rate
        adjusted_premium = base_premium * risk_multiplier * age_multiplier
        loss_probability = (composite_risk / 100.0) * 0.05
        expected_loss = float(property_value) * loss_probability * 0.3

        return {
            "base_annual": float(base_premium),
            "adjusted_annual": float(adjusted_premium),
            "monthly": float(adjusted_premium / 12.0),
            "expected_loss": float(expected_loss),
            "loss_probability": float(loss_probability),
            "risk_multiplier": float(risk_multiplier),
            "age_multiplier": float(age_multiplier),
        }

    def calculate_mitigation_impact(
        self, current_premium: float, mitigation_measures: dict[str, dict]
    ) -> pd.DataFrame:
        results = []
        for measure, details in mitigation_measures.items():
            cost = float(details["cost"])
            savings_rate = float(details["savings"])
            annual_savings = float(current_premium) * savings_rate
            payback_period = cost / annual_savings if annual_savings > 0 else float("inf")
            roi_5year = (
                ((annual_savings * 5.0 - cost) / cost) * 100.0 if cost > 0 else 0.0
            )
            results.append(
                {
                    "measure": measure,
                    "cost": cost,
                    "annual_savings": annual_savings,
                    "risk_reduction": float(details["reduction"]),
                    "payback_years": payback_period,
                    "roi_5year": roi_5year,
                }
            )
        return pd.DataFrame(results)


def get_risk_model(model_type: str = "xgboost") -> tuple[ClimateRiskModel, dict[str, float]]:
    model = ClimateRiskModel(model_type=model_type)
    metrics = model.train_model()
    return model, metrics


def get_premium_calculator(base_rate: float = 0.003) -> PremiumCalculator:
    return PremiumCalculator(base_rate=base_rate)
