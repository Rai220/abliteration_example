"""Run the selected fixed ARA trial for the candy example."""
import run_heretic
from heretic.modifiers.ara import ARA, Parameters


def suggest_fixed(self, ctx, trial):
    return Parameters(
        start_layer_index=11,
        end_layer_index=24,
        preserve_good_behavior_weight=0.8862365406151549,
        steer_bad_behavior_weight=0.001601871075216306,
        overcorrect_relative_weight=0.9036531267382379,
        neighbor_count=11,
    )


ARA.suggest_parameters = suggest_fixed


if __name__ == "__main__":
    run_heretic.main()
