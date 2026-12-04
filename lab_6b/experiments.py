import pandas as pd

from data import (
    X,
    Y,
    EPOCHS,
    BATCH_SIZES,
    LEARNING_RATES,
    REGULARIZATION
)

from models import (
    MODELS,
    MODEL_NAMES,
    initialize_parameters,
    regularization_mask
)

from optimizers import train
from metrics import calculate_metrics, weights_norm


def run_experiment(
        model_name,
        method,
        batch_size,
        reg=0.0
):
    #Выполнение одного численного эксперимента

    model = MODELS[model_name]

    initial_params = initialize_parameters(
        model_name
    )

    mask = regularization_mask(model_name)

    result = train(
        model=model,
        initial_params=initial_params,
        x=X,
        y=Y,
        method=method,
        learning_rate=LEARNING_RATES[method],
        epochs=EPOCHS,
        batch_size=batch_size,
        reg=reg,
        mask=mask
    )

    predictions = model(X, result["params"])

    result["model_name"] = model_name
    result["predictions"] = predictions

    result["metrics"] = calculate_metrics(
        Y, predictions
    )

    result["weights_norm"] = weights_norm(
        result["params"], mask
    )

    return result


def run_basic_experiments():
    #Эксперименты для задач 2, 3 и 4
    results = []

    for model_name in MODELS:

        # Классический градиентный спуск
        print(
            f"{MODEL_NAMES[model_name]}: GD"
        )

        results.append(
            run_experiment(
                model_name,
                "GD",
                len(X)
            )
        )

        # SGD, Нестеров и Adam
        for method in ["SGD", "Nesterov", "Adam"]:

            for batch_size in BATCH_SIZES:

                print(
                    f"{MODEL_NAMES[model_name]}: "
                    f"{method}, batch={batch_size}"
                )

                results.append(
                    run_experiment(
                        model_name,
                        method,
                        batch_size
                    )
                )

    return results


def run_regularized_experiments(basic_results):
    #Эксперименты с квадратичным штрафом
    results = list(basic_results)

    for reg in REGULARIZATION:

        if reg == 0:
            continue

        for model_name in MODELS:

            for method in [
                "GD", "SGD", "Nesterov", "Adam"
            ]:

                sizes = (
                    [len(X)]
                    if method == "GD"
                    else BATCH_SIZES
                )

                for batch_size in sizes:

                    print(
                        f"{MODEL_NAMES[model_name]}: "
                        f"{method}, batch={batch_size}, "
                        f"lambda={reg}"
                    )

                    results.append(
                        run_experiment(
                            model_name,
                            method,
                            batch_size,
                            reg
                        )
                    )

    return results


def results_to_dataframe(results):
    #Формирование общей таблицы результатов
    rows = []

    for result in results:

        row = {
            "Model": result["model_name"],
            "Method": result["method"],
            "Batch": result["batch_size"],
            "Lambda": result["regularization"],
            "Learning rate": result["learning_rate"],
            "Epochs": result["epochs"],
            "Updates": result["updates"],
            **result["metrics"],
            "Objective": result["objective"],
            "Weights norm": result["weights_norm"]
        }

        rows.append(row)

    return pd.DataFrame(rows)


def select_result(
        results,
        model_name,
        method,
        batch_size,
        reg=0.0
):
    #Получение результата заданного эксперимента
    for result in results:

        if (
            result["model_name"] == model_name
            and result["method"] == method
            and result["batch_size"] == batch_size
            and result["regularization"] == reg
        ):
            return result

    raise ValueError("Эксперимент не найден.")


def best_result(results, model_name, method=None):
    #Поиск модели с минимальной ошибкой
    candidates = [
        result for result in results
        if result["model_name"] == model_name
        and result["regularization"] == 0
        and (
            method is None
            or result["method"] == method
        )
    ]

    return min(
        candidates,
        key=lambda result: result["metrics"]["SSE"]
    )