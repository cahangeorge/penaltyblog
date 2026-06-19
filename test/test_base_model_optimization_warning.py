import penaltyblog as pb


def test_poisson_fit_uses_imported_optimize_warning_class():
    model = pb.models.PoissonGoalsModel(
        goals_home=[1, 2, 0, 1, 3, 1],
        goals_away=[0, 1, 1, 1, 0, 2],
        teams_home=["A", "B", "A", "C", "B", "C"],
        teams_away=["B", "A", "C", "A", "C", "B"],
    )

    model.fit(minimizer_options={"maxiter": 100})

    assert model.fitted is True
