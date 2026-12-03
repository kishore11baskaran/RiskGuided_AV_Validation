
import random

from src.riskguided_av.scenario.scenario_model import (
    DrivingScenario,
    Weather,
    Lighting,
    RoadType,
    SensorConditions,
)


class RandomScenarioGenerator:
    """
    Generates random autonomous driving test scenarios.

    This generator serves as the baseline for comparison
    with the future risk-guided scenario generation method.
    """

    def __init__(self, seed=None):
        self.rng = random.Random(seed)

        self.speed_ranges = {
            RoadType.URBAN: (0, 50),
            RoadType.HIGHWAY: (60, 130),
            RoadType.RURAL: (30, 90),
        }

    def generate_one(self, scenario_number):
        """
        Generate one random driving scenario.
        """

        if type(scenario_number) is not int or scenario_number <= 0:
            raise ValueError("Scenario number must be a positive integer")

        # Generate road type
        road_type = self.rng.choice(list(RoadType))

        # Generate environmental conditions
        weather = self.rng.choice(list(Weather))
        lighting = self.rng.choice(list(Lighting))

        # Generate vehicle speed based on road type
        min_speed, max_speed = self.speed_ranges[road_type]

        ego_speed = round(
            self.rng.uniform(min_speed, max_speed), 2
        )

        # Generate traffic density
        traffic_density = round(
            self.rng.uniform(0.0, 1.0), 2
        )

        # Generate pedestrian crossing condition
        pedestrian_crossing = (
            road_type != RoadType.HIGHWAY
            and self.rng.random() < 0.35
        )

        # Generate sensor disturbances
        sensor_conditions = SensorConditions(
            camera_noise=round(
                self.rng.uniform(0.0, 0.3), 3
            ),
            sensor_delay_ms=self.rng.randint(0, 200),
            missing_frames=self.rng.randint(0, 5),
        )

        # Create scenario object
        scenario = DrivingScenario(
            scenario_id=f"SC-RAND-{scenario_number:04d}",
            road_type=road_type,
            weather=weather,
            lighting=lighting,
            ego_speed_kmh=ego_speed,
            traffic_density=traffic_density,
            pedestrian_crossing=pedestrian_crossing,
            sensor_conditions=sensor_conditions,
        )

        return scenario

    def generate_many(self, count):
        """
        Generate multiple random driving scenarios.
        """

        if type(count) is not int or count <= 0:
            raise ValueError("Scenario count must be a positive integer")

        scenarios = []

        for number in range(1, count + 1):
            scenario = self.generate_one(number)
            scenarios.append(scenario)

        return scenarios
