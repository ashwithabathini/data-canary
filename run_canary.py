"""Run the full experiment suite and regenerate results/ + charts."""
from data_canary.experiments import main as run_experiments
from data_canary.charts import main as make_charts

if __name__ == "__main__":
    run_experiments()
    make_charts()
