import make_beautified_figures as base
import make_faithful_refined_figures as refined


def main():
    refined.apply_faithful_style()

    base.apply_style()
    base.plot_figure4()
    refined.copy_from_beautified("Figure4")

    refined.apply_faithful_style()
    refined.plot_figure1_original_structure()
    refined.plot_figure2_original_matrix_refined()
    refined.plot_figure3_original_structure()


if __name__ == "__main__":
    main()
