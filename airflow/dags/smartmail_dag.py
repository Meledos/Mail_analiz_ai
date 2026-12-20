from datetime import datetime, timezone

from airflow.sdk import DAG
from airflow.providers.standard.operators.bash import BashOperator


with DAG(
    dag_id="smartmail_pipeline",
    description="Автоматизация оценки и публикации модели SmartMail",
    start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    tags=["smartmail", "mlflow", "mlops"]
) as dag:

    prepare = BashOperator(
        task_id="prepare",
        bash_command=(
            "cd /app && "
            "/opt/smartmail_venv/bin/python -m src.pipeline prepare"
        )
    )

    evaluate = BashOperator(
        task_id="evaluate",
        bash_command=(
            "cd /app && "
            "/opt/smartmail_venv/bin/python -m src.pipeline evaluate"
        ),
        do_xcom_push=True
    )

    validate = BashOperator(
        task_id="validate",
        bash_command=(
            "cd /app && "
            '/opt/smartmail_venv/bin/python -m src.pipeline validate "$RUN_ID"'
        ),
        env={
            "RUN_ID": "{{ ti.xcom_pull(task_ids='evaluate') }}"
        },
        append_env=True
    )

    publish = BashOperator(
        task_id="publish",
        bash_command=(
            "cd /app && "
            '/opt/smartmail_venv/bin/python -m src.pipeline publish "$RUN_ID"'
        ),
        env={
            "RUN_ID": "{{ ti.xcom_pull(task_ids='evaluate') }}"
        },
        append_env=True
    )

    prepare >> evaluate >> validate >> publish