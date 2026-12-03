
from dataclasses import dataclass
from enum import Enum


class Weather(Enum):
    CLEAR = "clear"
    RAIN = "rain"
    FOG = "fog"
    SNOW = "snow"


class Lighting(Enum):
    DAY = "day"
    NIGHT = "night"
    DUSK = "dusk"


class RoadType(Enum):
    URBAN = "urban"
    HIGHWAY = "highway"
    RURAL = "rural"


@dataclass
class SensorConditions:
    camera_noise: float = 0.0
    sensor_delay_ms: int = 0
    missing_frames: int = 0

    def __post_init__(self):
        if not 0.0 <= self.camera_noise <= 1.0:
            raise ValueError("Camera noise must be between 0 and 1")

        if self.sensor_delay_ms < 0:
            raise ValueError("Sensor delay cannot be negative")

        if self.missing_frames < 0:
            raise ValueError("Missing frames cannot be negative")


@dataclass
class DrivingScenario:
    scenario_id: str
    road_type: RoadType
    weather: Weather
    lighting: Lighting

    ego_speed_kmh: float
    traffic_density: float

    pedestrian_crossing: bool
    sensor_conditions: SensorConditions

    def __post_init__(self):
        if not self.scenario_id.strip():
            raise ValueError("Scenario ID cannot be empty")

        if self.ego_speed_kmh < 0:
            raise ValueError("Vehicle speed cannot be negative")

        if not 0.0 <= self.traffic_density <= 1.0:
            raise ValueError(
                "Traffic density must be between 0 and 1"
            )

    def describe(self):
        return {
            "scenario_id": self.scenario_id,
            "road_type": self.road_type.value,
            "weather": self.weather.value,
            "lighting": self.lighting.value,
            "ego_speed_kmh": self.ego_speed_kmh,
            "traffic_density": self.traffic_density,
            "pedestrian_crossing": self.pedestrian_crossing,
            "sensor_conditions": {
                "camera_noise": self.sensor_conditions.camera_noise,
                "sensor_delay_ms": self.sensor_conditions.sensor_delay_ms,
                "missing_frames": self.sensor_conditions.missing_frames,
            },
        }
