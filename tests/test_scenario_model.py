
import pytest

from src.riskguided_av.scenario.scenario_model import (
    DrivingScenario,
    Weather,
    Lighting,
    RoadType,
    SensorConditions,
)


def test_create_driving_scenario():

    scenario = DrivingScenario(
        scenario_id="SC001",
        road_type=RoadType.URBAN,
        weather=Weather.RAIN,
        lighting=Lighting.NIGHT,
        ego_speed_kmh=50.0,
        traffic_density=0.7,
        pedestrian_crossing=True,
        sensor_conditions=SensorConditions(
            camera_noise=0.15,
            sensor_delay_ms=100,
            missing_frames=2,
        ),
    )

    assert scenario.scenario_id == "SC001"
    assert scenario.weather == Weather.RAIN
    assert scenario.ego_speed_kmh == 50.0


def test_invalid_camera_noise():

    with pytest.raises(ValueError):
        SensorConditions(camera_noise=1.5)


def test_invalid_vehicle_speed():

    with pytest.raises(ValueError):
        DrivingScenario(
            scenario_id="SC002",
            road_type=RoadType.URBAN,
            weather=Weather.CLEAR,
            lighting=Lighting.DAY,
            ego_speed_kmh=-10,
            traffic_density=0.5,
            pedestrian_crossing=False,
            sensor_conditions=SensorConditions(),
        )
