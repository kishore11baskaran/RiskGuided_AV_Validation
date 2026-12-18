
from riskguided_av.execution.carla_executor import CarlaExecutor

from riskguided_av.scenario.scenario_model import (
    DrivingScenario,
    Weather,
    Lighting,
    RoadType,
    SensorConditions,
)


scenario = DrivingScenario(
    scenario_id="CARLA_PID_TEST_001",
    road_type=RoadType.URBAN,
    weather=Weather.CLEAR,
    lighting=Lighting.DAY,
    ego_speed_kmh=20.0,
    traffic_density=0.2,
    pedestrian_crossing=False,
    sensor_conditions=SensorConditions(),
)

executor = CarlaExecutor()

try:
    result = executor.execute_scenario(
        scenario,
        duration=10,
    )

    print("\nCARLA PID TEST COMPLETED")
    print("Total observations:", len(result["observations"]))
    print("Total collisions:", result["collision_count"])
    print(
        "Total speed-control failures:",
        result["speed_control_failure_count"]
    )

except Exception as error:
    print("CARLA execution error:", error)

