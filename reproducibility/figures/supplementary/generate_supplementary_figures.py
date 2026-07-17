import make_faithful_refined_figures as refined


def main():
    refined.apply_faithful_style()
    refined.plot_supplementary_feature_importance_donut()
    refined.plot_metric_bar_grid_one_figure("supplementaryFigure2.py", "supplementaryFigure2")
    refined.plot_metric_bar_grid_one_figure("supplementaryFigure3.py", "supplementaryFigure3")
    refined.plot_metric_bar_grid_one_figure(
        "supplementaryFigure5.py",
        "supplementaryFigure4",
        missing_as_na=True,
    )
    refined.plot_supplementary_loss_curves()


if __name__ == "__main__":
    main()
