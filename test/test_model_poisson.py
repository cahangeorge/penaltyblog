import numpy as np
import pytest

import penaltyblog as pb


@pytest.mark.local
def test_poisson_model(fixtures):
    df = fixtures

    clf = pb.models.PoissonGoalsModel(
        df["goals_home"], df["goals_away"], df["team_home"], df["team_away"]
    )
    clf.fit()
    params = clf.get_params()
    assert params["attack_Man City"] > 1.0
    assert 0.2 < params["home_advantage"] < 0.3

    probs = clf.predict("Liverpool", "Wolves")
    assert type(probs) == pb.models.FootballProbabilityGrid
    assert type(probs.home_draw_away) == list
    assert len(probs.home_draw_away) == 3
    assert 0.6 < probs.total_goals("over", 1.5) < 0.8
    assert 0.9 < probs.asian_handicap("home", 1.5) < 1.0

    batch = clf.predict_many(
        ["Liverpool", "Chelsea"], ["Wolves", "Everton"], max_goals=6
    )
    assert isinstance(batch, list)
    assert len(batch) == 2
    assert all(isinstance(p, pb.models.FootballProbabilityGrid) for p in batch)
    single = clf.predict("Liverpool", "Wolves", max_goals=6)
    assert np.allclose(batch[0].grid, single.grid)

    with pytest.raises(ValueError):
        clf.predict_many(["Liverpool"], ["Wolves", "Everton"])
    with pytest.raises(ValueError):
        clf.predict_many(["Liverpool"], ["NotATeam"])


@pytest.mark.local
def test_poisson_model_accepts_read_only_pandas_slice():
    goals_home_source = np.array([2, 9, 1, 8, 3, 7, 1, 6, 2, 5, 0, 4])
    goals_away_source = np.array([1, 9, 0, 8, 1, 7, 0, 6, 1, 5, 2, 4])
    weights_source = np.array(
        [1.0, 9.0, 1.5, 8.0, 2.0, 7.0, 1.0, 6.0, 1.5, 5.0, 2.0, 4.0]
    )
    neutral_venue_source = np.array([0, 9, 1, 8, 0, 7, 1, 6, 0, 5, 1, 4])
    teams_home_source = np.array(
        ["A", "X", "B", "X", "C", "X", "D", "X", "A", "X", "B", "X"]
    )
    teams_away_source = np.array(
        ["B", "X", "C", "X", "D", "X", "A", "X", "C", "X", "D", "X"]
    )

    goals_home = goals_home_source[::2]
    goals_away = goals_away_source[::2]
    weights = weights_source[::2]
    neutral_venue = neutral_venue_source[::2]
    teams_home = teams_home_source[::2]
    teams_away = teams_away_source[::2]
    for values in (goals_home, goals_away, weights, neutral_venue):
        values.setflags(write=False)

    clf = pb.models.PoissonGoalsModel(
        goals_home,
        goals_away,
        teams_home,
        teams_away,
        weights,
        neutral_venue,
    )

    for values in (goals_home, goals_away, weights, neutral_venue):
        assert not values.flags.c_contiguous
        assert not values.flags.writeable

    for normalized, dtype, values in (
        (clf.goals_home, np.dtype("l"), [2, 1, 3, 1, 2, 0]),
        (clf.goals_away, np.dtype("l"), [1, 0, 1, 0, 1, 2]),
        (clf.weights, np.dtype(np.double), [1.0, 1.5, 2.0, 1.0, 1.5, 2.0]),
        (clf.neutral_venue, np.dtype("l"), [0, 1, 0, 1, 0, 1]),
    ):
        assert normalized.dtype == dtype
        assert normalized.flags.c_contiguous
        assert normalized.flags.writeable
        np.testing.assert_array_equal(normalized, values)

    clf.fit()
    assert clf.fitted


@pytest.mark.local
def test_poisson_minimizer_options(fixtures):
    df = fixtures
    clf = pb.models.PoissonGoalsModel(
        df["goals_home"], df["goals_away"], df["team_home"], df["team_away"]
    )
    # With very low maxiter, expect ValueError due to iteration limit
    with pytest.raises(ValueError) as excinfo:
        clf.fit(minimizer_options={"maxiter": 2, "disp": False})
    assert "Iteration limit reached" in str(excinfo.value)


@pytest.mark.local
def test_unfitted_raises_error(fixtures):
    df = fixtures
    clf = pb.models.PoissonGoalsModel(
        df["goals_home"], df["goals_away"], df["team_home"], df["team_away"]
    )

    with pytest.raises(ValueError):
        clf.predict("Liverpool", "Wolves")

    with pytest.raises(ValueError):
        clf.get_params()


@pytest.mark.local
def test_unfitted_repr(fixtures):
    df = fixtures
    clf = pb.models.PoissonGoalsModel(
        df["goals_home"], df["goals_away"], df["team_home"], df["team_away"]
    )

    repr = str(clf)
    assert "Status: Model not fitted" in repr


@pytest.mark.local
def test_poisson_with_gradient_enabled(fixtures):
    """Test that the model works correctly with gradient enabled (default behavior)."""
    df = fixtures

    clf = pb.models.PoissonGoalsModel(
        df["goals_home"], df["goals_away"], df["team_home"], df["team_away"]
    )

    # Test explicit gradient enabled
    clf.fit(use_gradient=True)
    assert clf.fitted

    params = clf.get_params()
    assert params["attack_Man City"] > 1.0
    assert 0.2 < params["home_advantage"] < 0.3

    # Test that predictions work
    probs = clf.predict("Liverpool", "Wolves")
    assert type(probs) == pb.models.FootballProbabilityGrid


@pytest.mark.local
def test_poisson_with_gradient_disabled(fixtures):
    """Test that the model works correctly with gradient disabled."""
    df = fixtures

    clf = pb.models.PoissonGoalsModel(
        df["goals_home"], df["goals_away"], df["team_home"], df["team_away"]
    )

    # Test gradient disabled
    clf.fit(use_gradient=False)
    assert clf.fitted

    params = clf.get_params()
    assert params["attack_Man City"] > 1.0
    assert 0.2 < params["home_advantage"] < 0.3

    # Test that predictions work
    probs = clf.predict("Liverpool", "Wolves")
    assert type(probs) == pb.models.FootballProbabilityGrid


@pytest.mark.local
def test_gradient_vs_no_gradient_consistency(fixtures):
    """Test that gradient and no-gradient approaches produce similar results."""
    df = fixtures

    # Model with gradient
    clf_grad = pb.models.PoissonGoalsModel(
        df["goals_home"], df["goals_away"], df["team_home"], df["team_away"]
    )
    clf_grad.fit(use_gradient=True)
    params_grad = clf_grad.get_params()

    # Model without gradient
    clf_no_grad = pb.models.PoissonGoalsModel(
        df["goals_home"], df["goals_away"], df["team_home"], df["team_away"]
    )
    clf_no_grad.fit(use_gradient=False)
    params_no_grad = clf_no_grad.get_params()

    # Parameters should be similar (within reasonable tolerance)
    for team in clf_grad.teams:
        attack_key = f"attack_{team}"
        defense_key = f"defense_{team}"

        # Allow for some numerical differences between gradient and no-gradient optimization
        assert (
            abs(params_grad[attack_key] - params_no_grad[attack_key]) < 0.1
        ), f"Attack parameter for {team} differs significantly"
        assert (
            abs(params_grad[defense_key] - params_no_grad[defense_key]) < 0.1
        ), f"Defense parameter for {team} differs significantly"

    # Home advantage should also be similar
    assert abs(params_grad["home_advantage"] - params_no_grad["home_advantage"]) < 0.05

    # Log likelihoods should be similar (gradient might be slightly better)
    assert abs(clf_grad.loglikelihood - clf_no_grad.loglikelihood) < 1.0


@pytest.mark.local
def test_gradient_function_correctness(fixtures):
    """Test that the gradient function produces reasonable gradients."""
    df = fixtures

    clf = pb.models.PoissonGoalsModel(
        df["goals_home"], df["goals_away"], df["team_home"], df["team_away"]
    )

    # Test gradient at initial parameters
    initial_params = clf._params.copy()
    gradient = clf._gradient(initial_params)

    # Gradient should be a numpy array of the right size
    expected_size = 2 * clf.n_teams + 1  # attack + defense + home_advantage
    assert isinstance(gradient, np.ndarray)
    assert len(gradient) == expected_size

    # Gradient should contain finite values
    assert np.all(np.isfinite(gradient))

    # Test gradient at fitted parameters (should be close to zero at optimum)
    clf.fit(use_gradient=True)
    fitted_params = clf._params.copy()
    fitted_gradient = clf._gradient(fitted_params)

    # At the optimum, gradients should be small (close to zero)
    # Note: exact zeros are not expected due to constraints
    assert np.all(np.abs(fitted_gradient) < 1.0), "Gradients at optimum should be small"


@pytest.mark.local
def test_poisson_gradient_numerical_consistency(fixtures):
    """Test that analytical gradient matches numerical gradient using scipy.optimize.check_grad."""
    from scipy.optimize import check_grad

    df = fixtures

    clf = pb.models.PoissonGoalsModel(
        df["goals_home"], df["goals_away"], df["team_home"], df["team_away"]
    )

    # Test gradient at initial parameters
    initial_params = clf._params.copy()

    # Use scipy's check_grad function to compare analytical vs numerical gradients
    gradient_error = check_grad(
        clf._loss_function,  # Function to differentiate
        clf._gradient,  # Analytical gradient function
        initial_params,  # Point at which to check
        epsilon=1e-7,  # Step size for numerical differentiation
    )

    # check_grad returns the 2-norm of the difference between gradients
    # For Poisson models, gradients should be simple and very accurate
    assert gradient_error < 1e-4, f"Gradient error {gradient_error:.2e} is too large"

    # Test at a different point with reasonable parameter values
    test_params = initial_params.copy()
    test_params[0] = 1.5  # Set first attack parameter to reasonable value

    gradient_error_mid = check_grad(
        clf._loss_function, clf._gradient, test_params, epsilon=1e-7
    )

    assert (
        gradient_error_mid < 1e-4
    ), f"Gradient error at test point {gradient_error_mid:.2e} is too large"


@pytest.mark.local
def test_default_gradient_behavior(fixtures):
    """Test that gradient is enabled by default."""
    df = fixtures

    clf = pb.models.PoissonGoalsModel(
        df["goals_home"], df["goals_away"], df["team_home"], df["team_away"]
    )

    # Default behavior should use gradient (no need to specify use_gradient=True)
    clf.fit()
    assert clf.fitted

    params = clf.get_params()
    assert params["attack_Man City"] > 1.0
