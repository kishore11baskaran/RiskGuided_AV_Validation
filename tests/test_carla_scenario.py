
from riskguided_av.execution.carla_executor import CarlaExecutor

from riskguided_av.scenario.scenario_model import (
    DrivingScenario,
    Weather,
    Lighting,
    RoadType,
    SensorConditions,
)


scenario = DrivingScenario(
    scenario_id="CARLA_TEST_001",
    road_type=RoadType.URBAN,
    weather=Weather.RAIN,
    lighting=Lighting.DAY,
    ego_speed_kmh=20.0,
    traffic_density=0.2,
    pedestrian_crossing=False,
    sensor_conditions=SensorConditions(
        camera_noise=0.1,
        sensor_delay_ms=50,
        missing_frames=1,
    ),
)

executor = None

try:
    executor = CarlaExecutor()

    observations = executor.execute_scenario(
        scenario,
        duration=5,
    )

    print("\nScenario execution completed.")
    print("Total observations:", len(observations))

except Exception as error:
    print("Scenario execution failed:", error)

finally:
    if executor is not None:
        executor.cleanup()
