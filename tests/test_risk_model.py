
import pytest

from src.riskguided_av.risk.risk_model import (
    HybridRiskAssessment,
    RiskConfig,
)

from src.riskguided_av.scenario.scenario_model import (
    DrivingScenario,
    Weather,
    Lighting,
    RoadType,
    SensorConditions,
)


# ============================================================
# 1. TEST SCENARIO FACTORY
# ============================================================

def create_scenario(
    scenario_id="SC-TEST-001",
    road_type=RoadType.URBAN,
    weather=Weather.CLEAR,
    lighting=Lighting.DAY,
    speed=30.0,
    traffic_density=0.3,
    pedestrian=False,
    camera_noise=0.1,
    sensor_delay=20,
    missing_frames=0,
):

    return DrivingScenario(
        scenario_id=scenario_id,
        road_type=road_type,
        weather=weather,
        lighting=lighting,
        ego_speed_kmh=speed,
        traffic_density=traffic_density,
        pedestrian_crossing=pedestrian,
        sensor_conditions=SensorConditions(
            camera_noise=camera_noise,
            sensor_delay_ms=sensor_delay,
            missing_frames=missing_frames,
        ),
    )


# ============================================================
# 2. TEST RISK MODEL INITIALIZATION
# ============================================================

def test_risk_model_initialization():

    model = HybridRiskAssessment()

    assert model is not None
    assert isinstance(model.config, RiskConfig)


# ============================================================
# 3. TEST NORMALIZATION
# ============================================================

def test_normalization():

    model = HybridRiskAssessment()

    assert model.normalize(50, 100) == 0.5
    assert model.normalize(100, 100) == 1.0
    assert model.normalize(150, 100) == 1.0
    assert model.normalize(-10, 100) == 0.0


def test_normalization_rejects_invalid_maximum():

    model = HybridRiskAssessment()

    with pytest.raises(ValueError):
        model.normalize(50, 0)


# ============================================================
# 4. TEST ENVIRONMENTAL RISK
# ============================================================

def test_environment_risk():

    model = HybridRiskAssessment()

    scenario = create_scenario(
        weather=Weather.FOG,
        lighting=Lighting.NIGHT,
        road_type=RoadType.URBAN,
    )

    result = model.calculate_environment_risk(scenario)

    expected = (
        0.45 * 0.85
        + 0.35 * 0.75
        + 0.20 * 0.65
    )

    assert result["score"] == pytest.approx(expected)

    assert result["weather"] == 0.85
    assert result["lighting"] == 0.75
    assert result["road"] == 0.65


# ============================================================
# 5. TEST TRAFFIC RISK
# ============================================================

def test_traffic_risk():

    model = HybridRiskAssessment()

    scenario = create_scenario(
        road_type=RoadType.URBAN,
        speed=50,
        traffic_density=0.8,
        pedestrian=True,
    )

    result = model.calculate_traffic_risk(scenario)

    assert result["speed_exposure"] == 1.0
    assert result["traffic_density"] == 0.8
    assert result["pedestrian"] == 1.0

    expected = (
        0.30 * 1.0
        + 0.25 * 0.8
        + 0.45 * 1.0
    )

    assert result["score"] == pytest.approx(expected)


# ============================================================
# 6. TEST SENSOR DEGRADATION RISK
# ============================================================

def test_sensor_risk():

    model = HybridRiskAssessment()

    scenario = create_scenario(
        camera_noise=0.8,
        sensor_delay=100,
        missing_frames=2,
    )

    result = model.calculate_sensor_risk(scenario)

    assert result["camera_noise"] == 0.8
    assert result["sensor_delay"] == 0.5
    assert result["missing_frames"] == 0.4

    expected = (
        0.35 * 0.8
        + 0.35 * 0.5
        + 0.30 * 0.4
    )

    assert result["score"] == pytest.approx(expected)


# ============================================================
# 7. TEST INTERACTION RISK
# ============================================================

def test_interaction_risk():

    model = HybridRiskAssessment()

    scenario = create_scenario(
        weather=Weather.FOG,
        lighting=Lighting.NIGHT,
        pedestrian=True,
        camera_noise=0.8,
        sensor_delay=150,
        missing_frames=3,
    )

    environment = model.calculate_environment_risk(scenario)

    traffic = model.calculate_traffic_risk(scenario)

    sensor = model.calculate_sensor_risk(scenario)

    result = model.calculate_interaction_risk(
        scenario,
        environment,
        traffic,
        sensor,
    )

    assert 0.0 <= result["score"] <= 1.0

    assert result["pedestrian_sensor"] > 0

    assert result["visibility_sensor"] > 0

    assert result["speed_pedestrian"] > 0


# ============================================================
# 8. TEST RISK CLASSIFICATION
# ============================================================

@pytest.mark.parametrize(
    "score, expected",
    [
        (0, "LOW"),
        (24.99, "LOW"),
        (25, "MODERATE"),
        (49.99, "MODERATE"),
        (50, "HIGH"),
        (74.99, "HIGH"),
        (75, "CRITICAL"),
        (100, "CRITICAL"),
    ],
)
def test_risk_classification(score, expected):

    model = HybridRiskAssessment()

    result = model.classify_risk(score)

    assert result == expected


# ============================================================
# 9. TEST COMPLETE RISK ASSESSMENT
# ============================================================

def test_complete_risk_assessment():

    model = HybridRiskAssessment()

    scenario = create_scenario(
        scenario_id="SC-TEST-002",
        weather=Weather.FOG,
        lighting=Lighting.NIGHT,
        road_type=RoadType.URBAN,
        speed=45,
        traffic_density=0.8,
        pedestrian=True,
        camera_noise=0.7,
        sensor_delay=150,
        missing_frames=3,
    )

    result = model.assess(scenario)

    assert result["scenario_id"] == "SC-TEST-002"

    assert 0 <= result["risk_score"] <= 100

    assert result["risk_level"] in [
        "LOW",
        "MODERATE",
        "HIGH",
        "CRITICAL",
    ]

    assert set(result["component_scores"].keys()) == {
        "environment",
        "traffic",
        "sensor",
        "interaction",
    }


# ============================================================
# 10. TEST SCORE BOUNDARIES
# ============================================================

def test_risk_score_boundaries():

    model = HybridRiskAssessment()

    scenario = create_scenario(
        weather=Weather.CLEAR,
        lighting=Lighting.DAY,
        road_type=RoadType.HIGHWAY,
        speed=0,
        traffic_density=0,
        pedestrian=False,
        camera_noise=0,
        sensor_delay=0,
        missing_frames=0,
    )

    result = model.assess(scenario)

    assert result["risk_score"] >= 0

    assert result["risk_score"] <= 100


# ============================================================
# 11. TEST REPRODUCIBILITY
# ============================================================

def test_risk_assessment_reproducibility():

    model = HybridRiskAssessment()

    scenario = create_scenario(
        weather=Weather.RAIN,
        lighting=Lighting.DUSK,
        pedestrian=True,
        camera_noise=0.5,
        sensor_delay=100,
    )

    result_1 = model.assess(scenario)

    result_2 = model.assess(scenario)

    assert result_1 == result_2


# ============================================================
# 12. TEST INVALID RISK CONFIGURATION
# ============================================================

def test_invalid_risk_weights():

    with pytest.raises(ValueError):

        RiskConfig(
            environment_weight=0.5,
            traffic_weight=0.5,
            sensor_weight=0.5,
            interaction_weight=0.5,
        )


def test_invalid_sensor_reference():

    with pytest.raises(ValueError):

        RiskConfig(max_sensor_delay_ms=0)


def test_invalid_missing_frame_reference():

    with pytest.raises(ValueError):

        RiskConfig(max_missing_frames=0)
