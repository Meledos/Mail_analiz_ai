import pandas as pd

from src.config import (
    LOG_PATH,
    MAX_AVG_LATENCY_MS,
    MAX_P95_LATENCY_MS,
    MAX_SERVER_ERROR_RATE,
    MAX_NOISE_RATIO,
    MIN_AVG_STRENGTH,
    MIN_MONITORING_REQUESTS,
    MONITORING_WINDOW
)


# Загрузка логов
def load_logs():
    if not LOG_PATH.exists() or LOG_PATH.stat().st_size == 0:
        return pd.DataFrame()

    df = pd.read_json(
        LOG_PATH,
        lines=True,
        encoding="utf-8"
    )

    if "cold_start" not in df.columns:
        df["cold_start"] = pd.NA

    return df


# Расчет эксплуатационных метрик
def calculate_metrics(df):
    predict_df = df[
        df["endpoint"] == "/predict"
    ].tail(MONITORING_WINDOW)

    success_df = predict_df[
        predict_df["status_code"] == 200
    ]

    warm_df = success_df[
        success_df["cold_start"].eq(False).fillna(False)
    ]

    cold_df = success_df[
        success_df["cold_start"].eq(True).fillna(False)
    ]

    metrics = {
        "total_requests": len(df),

        "predict_requests": len(predict_df),

        "successful_predictions": len(success_df),

        "warm_requests": len(warm_df),

        "cold_starts": len(cold_df),

        "client_errors": int(
            predict_df["status_code"].between(400, 499).sum()
        ),

        "server_errors": int(
            (predict_df["status_code"] >= 500).sum()
        )
    }

    if not predict_df.empty:
        metrics["server_error_rate_percent"] = round(
            (predict_df["status_code"] >= 500).mean() * 100,
            2
        )

    if not cold_df.empty:
        metrics["avg_cold_start_ms"] = round(
            cold_df["latency_ms"].mean(),
            2
        )

    if not warm_df.empty:
        metrics.update({
            "avg_latency_ms": round(
                warm_df["latency_ms"].mean(),
                2
            ),

            "p95_latency_ms": round(
                warm_df["latency_ms"].quantile(0.95),
                2
            ),

            "max_latency_ms": round(
                warm_df["latency_ms"].max(),
                2
            )
        })

    if not success_df.empty:
        metrics.update({
            "noise_ratio_percent": round(
                (success_df["cluster"] == -1).mean() * 100,
                2
            ),

            "avg_strength": round(
                success_df["strength"].mean(),
                4
            )
        })

    return metrics


# Проверка превышения допустимых порогов
def check_alerts(metrics):
    alerts = []

    # Проверка серверных ошибок
    if metrics["predict_requests"] >= MIN_MONITORING_REQUESTS:

        if metrics["server_error_rate_percent"] > MAX_SERVER_ERROR_RATE:
            alerts.append(
                "Превышен допустимый процент серверных ошибок"
            )

    # Проверка производительности
    if metrics["warm_requests"] >= MIN_MONITORING_REQUESTS:

        if metrics["avg_latency_ms"] > MAX_AVG_LATENCY_MS:
            alerts.append(
                "Превышено среднее время ответа"
            )

        if metrics["p95_latency_ms"] > MAX_P95_LATENCY_MS:
            alerts.append(
                "Превышен допустимый порог P95"
            )

    # Проверка показателей кластеризации
    if metrics["successful_predictions"] >= MIN_MONITORING_REQUESTS:

        if metrics["noise_ratio_percent"] > MAX_NOISE_RATIO:
            alerts.append(
                "Высокая доля нераспределенных писем"
            )

        if metrics["avg_strength"] < MIN_AVG_STRENGTH:
            alerts.append(
                "Низкая средняя принадлежность кластеру"
            )

    return alerts


# Вывод метрик
def show_metrics(metrics):
    print("\nМетрики мониторинга SmartMail")
    print("-" * 50)

    for name, value in metrics.items():
        print(f"{name}: {value}")


# Вывод предупреждений
def show_alerts(metrics):
    alerts = check_alerts(metrics)

    print("\nСостояние системы")
    print("-" * 50)

    if alerts:
        for alert in alerts:
            print(f"WARNING: {alert}")

    elif metrics["warm_requests"] < MIN_MONITORING_REQUESTS:
        print("Недостаточно данных для полной оценки")

    else:
        print("OK: Все показатели в пределах нормы")


# Распределение писем по кластерам
def show_cluster_distribution(df):
    predict_df = df[
        df["endpoint"] == "/predict"
    ].tail(MONITORING_WINDOW)

    success_df = predict_df[
        predict_df["status_code"] == 200
    ]

    if not success_df.empty:
        print("\nРаспределение писем по кластерам")
        print("-" * 50)

        print(
            success_df["cluster"]
            .astype(int)
            .value_counts()
        )


# Запуск мониторинга
def run_monitoring():
    df = load_logs()

    if df.empty:
        print("Логи отсутствуют")
        return

    metrics = calculate_metrics(df)

    show_metrics(metrics)
    show_cluster_distribution(df)
    show_alerts(metrics)


if __name__ == "__main__":
    run_monitoring()