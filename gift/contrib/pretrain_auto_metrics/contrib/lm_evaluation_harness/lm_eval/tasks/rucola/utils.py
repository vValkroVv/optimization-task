def doc_to_target(doc):
    if doc["error_type"] == "0":
        return "No violations"
    return doc["error_type"]


def process_results_binary(doc, results):
    lls = [ll for ll, _ in results]
    gold = int(doc["acceptable"])
    pred = int(lls[1] > lls[0])
    return {
        "acc": float(pred == gold),
        "mcc": (gold, pred),
        "auroc": (gold, lls[1] - lls[0]),
    }


def auroc(items):
    from sklearn.metrics import roc_auc_score

    golds, margins = zip(*items)
    return roc_auc_score(golds, margins)
