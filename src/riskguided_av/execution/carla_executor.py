
import carla
import random
import time

from riskguided_av.execution.vehicle_controller import PIDSpeedController


class CarlaExecutor:
    """Execute research driving scenarios in CARLA."""

    def __init__(self, host="localhost", port=2000, timeout=30.0):
        self.client = carla.Client(host, port)
        self.client.set_timeout(timeout)

        self.world = self.client.get_world()
        self.vehicle = None
        self.actors = []
        self.collision_events = []

        print("Connected to CARLA:", self.client.get_server_version())
        print("Current map:", self.world.get_map().name)

    def apply_weather(self, scenario):
        """Apply scenario weather and lighting."""

        weather = carla.WeatherParameters()

        if scenario.weather.value == "rain":
            weather.cloudiness = 80.0
            weather.precipitation = 70.0
            weather.wetness = 80.0

        elif scenario.weather.value == "fog":
            weather.cloudiness = 90.0
            weather.fog_density = 75.0
            weather.fog_distance = 30.0

        elif scenario.weather.value == "snow":
            weather.cloudiness = 90.0
            weather.precipitation = 50.0
            weather.wetness = 70.0

        if scenario.lighting.value == "night":
            weather.sun_altitude_angle = -20.0
        elif scenario.lighting.value == "dusk":
            weather.sun_altitude_angle = 5.0
        else:
            weather.sun_altitude_angle = 45.0

        self.world.set_weather(weather)

        print(
            f"Weather: {scenario.weather.value}, "
            f"Lighting: {scenario.lighting.value}"
        )

    def spawn_ego_vehicle(self):
        """Spawn the ego vehicle."""

        library = self.world.get_blueprint_library()
        blueprint = library.filter("vehicle.tesla.model3")[0]

        spawn_points = self.world.get_map().get_spawn_points()
        random.shuffle(spawn_points)

        for point in spawn_points:
            self.vehicle = self.world.try_spawn_actor(
                blueprint, point
            )

            if self.vehicle is not None:
                self.actors.append(self.vehicle)
                print("Ego vehicle spawned:", self.vehicle.id)
                return self.vehicle

        raise RuntimeError("Unable to spawn ego vehicle.")

    def spawn_collision_sensor(self):
        """Attach a collision sensor to the ego vehicle."""

        blueprint_library = self.world.get_blueprint_library()
        sensor_bp = blueprint_library.find("sensor.other.collision")

        sensor = self.world.spawn_actor(
            sensor_bp,
            carla.Transform(),
            attach_to=self.vehicle
        )

        sensor.listen(self._on_collision)

        self.actors.append(sensor)
        print("Collision sensor attached:", sensor.id)

    def _on_collision(self, event):
        """Record collision events."""

        other_actor = event.other_actor

        collision = {
            "frame": event.frame,
            "other_actor_id": other_actor.id,
            "other_actor_type": other_actor.type_id,
            "intensity": round(
                event.normal_impulse.length(), 2
            )
        }

        self.collision_events.append(collision)

        print("COLLISION DETECTED:", collision)

    def spawn_traffic(self, density):
        """Spawn surrounding vehicles."""

        library = self.world.get_blueprint_library()
        vehicle_blueprints = library.filter("vehicle.*")

        spawn_points = self.world.get_map().get_spawn_points()
        random.shuffle(spawn_points)

        traffic_count = int(density * 10)

        for point in spawn_points:
            if traffic_count <= 0:
                break

            blueprint = random.choice(vehicle_blueprints)
            actor = self.world.try_spawn_actor(blueprint, point)

            if actor is not None:
                actor.set_autopilot(True)
                self.actors.append(actor)
                traffic_count -= 1

        print("Surrounding traffic spawned.")

    def spawn_pedestrian(self):
        """Spawn a pedestrian."""

        library = self.world.get_blueprint_library()
        walkers = library.filter("walker.pedestrian.*")

        if not walkers:
            print("No pedestrian blueprint available.")
            return

        location = self.world.get_random_location_from_navigation()

        if location is None:
            print("No pedestrian navigation point found.")
            return

        blueprint = random.choice(walkers)
        transform = carla.Transform(location)

        pedestrian = self.world.try_spawn_actor(
            blueprint, transform
        )

        if pedestrian is not None:
            self.actors.append(pedestrian)
            print("Pedestrian spawned:", pedestrian.id)

    
    def execute_scenario(self, scenario, duration=10):
        """Execute scenario using PID control and failure monitoring."""

        try:
            print("\nExecuting scenario:", scenario.scenario_id)

            self.collision_events.clear()

            self.apply_weather(scenario)
            self.spawn_ego_vehicle()
            self.spawn_collision_sensor()
            self.spawn_traffic(scenario.traffic_density)

            if scenario.pedestrian_crossing:
                self.spawn_pedestrian()

            self.vehicle.set_autopilot(False)

            controller = PIDSpeedController()
            controller.reset()

            target_speed = scenario.ego_speed_kmh
            dt = 0.1
            observations = []

            # Speed-control failure detection
            speed_tolerance = 2.0
            consecutive_failure_limit = 3

            consecutive_speed_errors = 0
            speed_control_failures = []

            print("Target speed:", target_speed, "km/h")
            print("Starting PID-controlled vehicle...")

            total_steps = int(duration / dt)

            for step in range(total_steps):

                if not self.vehicle.is_alive:
                    print("Ego vehicle is no longer active.")
                    break

                velocity = self.vehicle.get_velocity()

                current_speed = (
                    velocity.x ** 2
                    + velocity.y ** 2
                    + velocity.z ** 2
                ) ** 0.5 * 3.6

                result = controller.update(
                    target_speed=target_speed,
                    current_speed=current_speed,
                    dt=dt
                )

                control = carla.VehicleControl(
                    throttle=result["throttle"],
                    steer=0.0,
                    brake=result["brake"]
                )

                self.vehicle.apply_control(control)

                # Record observations once per second
                if (step + 1) % 10 == 0:

                    observation = {
                        "scenario_id": scenario.scenario_id,
                        "time_seconds": round((step + 1) * dt, 1),
                        "target_speed_kmh": target_speed,
                        "speed_kmh": round(current_speed, 2),
                        "throttle": result["throttle"],
                        "brake": result["brake"],
                        "speed_error": result["speed_error"],
                        "collision_count": len(self.collision_events)
                    }

                    observations.append(observation)

                    # Detect speed-control failure
                    speed_error = abs(current_speed - target_speed)

                    if speed_error > speed_tolerance:
                        consecutive_speed_errors += 1
                    else:
                        consecutive_speed_errors = 0

                    if consecutive_speed_errors >= consecutive_failure_limit:

                        failure = {
                            "scenario_id": scenario.scenario_id,
                            "time_seconds": round((step + 1) * dt, 1),
                            "target_speed_kmh": target_speed,
                            "actual_speed_kmh": round(current_speed, 2),
                            "speed_error_kmh": round(speed_error, 2),
                            "failure_type": "SPEED_CONTROL_FAILURE"
                        }

                        speed_control_failures.append(failure)

                        print("SPEED CONTROL FAILURE:", failure)

                        consecutive_speed_errors = 0

                    print(observation)

                time.sleep(dt)

            print("\nScenario execution completed.")
            print("Total observations:", len(observations))
            print("Total collisions:", len(self.collision_events))
            print("Total speed-control failures:", len(speed_control_failures))

            return {
                "scenario_id": scenario.scenario_id,
                "observations": observations,
                "collisions": list(self.collision_events),
                "collision_count": len(self.collision_events),
                "speed_control_failures": speed_control_failures,
                "speed_control_failure_count": len(speed_control_failures)
            }

        finally:
            self.cleanup()

    def cleanup(self):
        """Remove all actors created during scenario execution."""

        for actor in reversed(self.actors):
            try:
                if actor is not None and actor.is_alive:
                    actor.destroy()
            except Exception as error:
                print("Actor cleanup warning:", error)

        self.actors.clear()
        self.vehicle = None

        print("Scenario actors cleaned up.")