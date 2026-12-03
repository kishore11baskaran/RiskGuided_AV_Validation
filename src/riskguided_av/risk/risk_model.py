
from dataclasses import dataclass, field
from typing import Dict, Any

from src.riskguided_av.scenario.scenario_model import DrivingScenario


# ============================================================
# 1. RISK MODEL CONFIGURATION
# ============================================================

@dataclass(frozen=True)
class RiskConfig:

    # Provisional engineering reference limits.
    # These are model parameters, NOT legal safety limits.

    max_sensor_delay_ms: float = 200.0
    max_missing_frames: float = 5.0

    reference_speed_by_road: Dict[str, float] = field(
        default_factory=lambda: {
            "urban": 50.0,
            "rural": 80.0,
            "highway": 110.0,
        }
    )

    # Overall component weights

    environment_weight: float = 0.25
    traffic_weight: float = 0.30
    sensor_weight: float = 0.30
    interaction_weight: float = 0.15

    def __post_init__(self):

        if self.max_sensor_delay_ms <= 0:
            raise ValueError("Maximum sensor delay must be positive")

        if self.max_missing_frames <= 0:
            raise ValueError("Maximum missing frames must be positive")

        weights = [
            self.environment_weight,
            self.traffic_weight,
            self.sensor_weight,
            self.interaction_weight,
        ]

        if any(weight < 0 for weight in weights):
            raise ValueError("Risk weights cannot be negative")

        if abs(sum(weights) - 1.0) > 1e-9:
            raise ValueError("Risk weights must sum to 1.0")

        if any(speed <= 0 for speed in self.reference_speed_by_road.values()):
            raise ValueError("Reference speeds must be positive")


# ============================================================
# 2. HYBRID RISK ASSESSMENT ENGINE
# ============================================================

class HybridRiskAssessment:

    def __init__(self, config: RiskConfig = None):

        self.config = config or RiskConfig()

        # Environmental severity assumptions

        self.weather_risk = {
            "clear": 0.0,
            "rain": 0.45,
            "fog": 0.85,
            "snow": 0.65,
        }

        self.lighting_risk = {
            "day": 0.0,
            "dusk": 0.40,
            "night": 0.75,
        }

        self.road_risk = {
            "urban": 0.65,
            "rural": 0.45,
            "highway": 0.35,
        }

    # --------------------------------------------------------
    # 3. NORMALIZATION
    # --------------------------------------------------------

    @staticmethod
    def normalize(value, maximum):

        if maximum <= 0:
            raise ValueError("Normalization maximum must be positive")

        return max(0.0, min(float(value) / maximum, 1.0))

    # --------------------------------------------------------
    # 4. ENVIRONMENTAL RISK
    # --------------------------------------------------------

    def calculate_environment_risk(self, scenario):

        weather = self.weather_risk[scenario.weather.value]

        lighting = self.lighting_risk[scenario.lighting.value]

        road = self.road_risk[scenario.road_type.value]

        score = (
            0.45 * weather
            + 0.35 * lighting
            + 0.20 * road
        )

        return {
            "score": score,
            "weather": weather,
            "lighting": lighting,
            "road": road,
        }

    # --------------------------------------------------------
    # 5. TRAFFIC AND PEDESTRIAN RISK
    # --------------------------------------------------------

    def calculate_traffic_risk(self, scenario):

        road_type = scenario.road_type.value

        reference_speed = self.config.reference_speed_by_road.get(
            road_type
        )

        if reference_speed is None:
            raise ValueError(
                f"No reference speed configured for {road_type}"
            )

        # Speed is treated as an exposure proxy,
        # not as a legal speed-limit violation.

        speed_exposure = self.normalize(
            scenario.ego_speed_kmh,
            reference_speed
        )

        density = scenario.traffic_density

        pedestrian = float(scenario.pedestrian_crossing)

        score = (
            0.30 * speed_exposure
            + 0.25 * density
            + 0.45 * pedestrian
        )

        return {
            "score": score,
            "speed_exposure": speed_exposure,
            "traffic_density": density,
            "pedestrian": pedestrian,
        }

    # --------------------------------------------------------
    # 6. SENSOR DEGRADATION RISK
    # --------------------------------------------------------

    def calculate_sensor_risk(self, scenario):

        sensor = scenario.sensor_conditions

        noise = sensor.camera_noise

        delay = self.normalize(
            sensor.sensor_delay_ms,
            self.config.max_sensor_delay_ms
        )

        missing_frames = self.normalize(
            sensor.missing_frames,
            self.config.max_missing_frames
        )

        score = (
            0.35 * noise
            + 0.35 * delay
            + 0.30 * missing_frames
        )

        return {
            "score": score,
            "camera_noise": noise,
            "sensor_delay": delay,
            "missing_frames": missing_frames,
        }

    # --------------------------------------------------------
    # 7. INTERACTION RISK
    # --------------------------------------------------------

    def calculate_interaction_risk(
        self,
        scenario,
        environment,
        traffic,
        sensor
    ):

        # Interaction 1:
        # Pedestrian presence combined with sensor degradation.

        pedestrian_sensor = (
            traffic["pedestrian"] * sensor["score"]
        )

        # Interaction 2:
        # Poor environmental visibility combined with
        # sensor degradation.

        visibility_risk = max(
            environment["weather"],
            environment["lighting"]
        )

        visibility_sensor = (
            visibility_risk * sensor["score"]
        )

        # Interaction 3:
        # Higher speed exposure combined with
        # pedestrian presence.

        speed_pedestrian = (
            traffic["speed_exposure"]
            * traffic["pedestrian"]
        )

        score = (
            0.40 * pedestrian_sensor
            + 0.35 * visibility_sensor
            + 0.25 * speed_pedestrian
        )

        return {
            "score": score,
            "pedestrian_sensor": pedestrian_sensor,
            "visibility_sensor": visibility_sensor,
            "speed_pedestrian": speed_pedestrian,
        }

    # --------------------------------------------------------
    # 8. RISK CLASSIFICATION
    # --------------------------------------------------------

    @staticmethod
    def classify_risk(score):

        if score < 25:
            return "LOW"

        elif score < 50:
            return "MODERATE"

        elif score < 75:
            return "HIGH"

        return "CRITICAL"

    # --------------------------------------------------------
    # 9. COMPLETE SCENARIO ASSESSMENT
    # --------------------------------------------------------

    def assess(self, scenario):

        environment = self.calculate_environment_risk(scenario)

        traffic = self.calculate_traffic_risk(scenario)

        sensor = self.calculate_sensor_risk(scenario)

        interaction = self.calculate_interaction_risk(
            scenario,
            environment,
            traffic,
            sensor
        )

        config = self.config

        # Calculate weighted component contributions

        component_contributions = {

            "environment": (
                100 * config.environment_weight * environment["score"]
            ),

            "traffic": (
                100 * config.traffic_weight * traffic["score"]
            ),

            "sensor": (
                100 * config.sensor_weight * sensor["score"]
            ),

            "interaction": (
                100 * config.interaction_weight * interaction["score"]
            ),
        }

        # Calculate individual feature contributions

        feature_contributions = {

            # Environmental features

            "environment_weather": (
                100 * config.environment_weight
                * 0.45 * environment["weather"]
            ),

            "environment_lighting": (
                100 * config.environment_weight
                * 0.35 * environment["lighting"]
            ),

            "environment_road": (
                100 * config.environment_weight
                * 0.20 * environment["road"]
            ),

            # Traffic features

            "traffic_speed_exposure": (
                100 * config.traffic_weight
                * 0.30 * traffic["speed_exposure"]
            ),

            "traffic_density": (
                100 * config.traffic_weight
                * 0.25 * traffic["traffic_density"]
            ),

            "traffic_pedestrian": (
                100 * config.traffic_weight
                * 0.45 * traffic["pedestrian"]
            ),

            # Sensor features

            "sensor_camera_noise": (
                100 * config.sensor_weight
                * 0.35 * sensor["camera_noise"]
            ),

            "sensor_delay": (
                100 * config.sensor_weight
                * 0.35 * sensor["sensor_delay"]
            ),

            "sensor_missing_frames": (
                100 * config.sensor_weight
                * 0.30 * sensor["missing_frames"]
            ),

            # Interaction features

            "interaction_pedestrian_sensor": (
                100 * config.interaction_weight
                * 0.40 * interaction["pedestrian_sensor"]
            ),

            "interaction_visibility_sensor": (
                100 * config.interaction_weight
                * 0.35 * interaction["visibility_sensor"]
            ),

            "interaction_speed_pedestrian": (
                100 * config.interaction_weight
                * 0.25 * interaction["speed_pedestrian"]
            ),
        }

        # Calculate total risk score

        total_score = round(
            sum(component_contributions.values()),
            2
        )

        # Identify dominant feature

        dominant_feature = max(
            feature_contributions,
            key=feature_contributions.get
        )

        dominant_feature_score = feature_contributions[
            dominant_feature
        ]

        # Return complete assessment results

        return {

            "scenario_id": scenario.scenario_id,

            "risk_score": total_score,

            "risk_level": self.classify_risk(total_score),

            "component_scores": {

                name: round(score * 100, 2)

                for name, score in {
                    "environment": environment["score"],
                    "traffic": traffic["score"],
                    "sensor": sensor["score"],
                    "interaction": interaction["score"],
                }.items()
            },

            "component_contributions": {

                name: round(value, 2)

                for name, value in component_contributions.items()
            },

            "feature_contributions": {

                name: round(value, 4)

                for name, value in feature_contributions.items()
            },

            "dominant_feature": dominant_feature,

            "dominant_feature_contribution": round(
                dominant_feature_score, 4
            ),

            "feature_scores": {

                "environment": environment,

                "traffic": traffic,

                "sensor": sensor,

                "interaction": interaction,
            },
        }
