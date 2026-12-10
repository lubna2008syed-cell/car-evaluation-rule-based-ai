# assessment 1 -  2 rule based AI algorithms using the car evaluation dataset
# research question: To what extent do priority-based and weighted
# rule-based AI systems differ in classifying car acceptability, in
# terms of accuracy, classification performance and interpretability?

import csv
import os
import random

# LOAD AND INSPECT THE DATASET
columns = ["buying", "maint", "doors", "persons", "lug_boot", "safety", "class"]

with open("DATASET/car evaluation_with.csv", "r", newline="") as file:
    reader = csv.reader(file)
    data = [row for row in reader if row]   

print("CAR EVALUATION DATASET")
print("----------------------")
print("Number of records:", len(data))
print("Number of columns:", len(columns))
print("\nColumn names:")
print(columns)
print("\nFirst record:")
print(data[0])

# STRATIFIED 80/20 TRAIN/TEST SPLIT 

class_groups = {}
for record in data:
    car_class = record[6]
    class_groups.setdefault(car_class, []).append(record)

random.seed(42)
training_data = []
testing_data = []

for car_class in class_groups:
    records = class_groups[car_class].copy()
    random.shuffle(records)
    test_size = round(len(records) * 0.20)
    testing_data.extend(records[:test_size])
    training_data.extend(records[test_size:])

print("\nDATASET SPLIT")
print("-------------")
print("Training records:", len(training_data))
print("Testing records:", len(testing_data))
print("\nTesting records for each class:")
for car_class in class_groups:
    count = sum(1 for record in testing_data if record[6] == car_class)
    print(car_class, ":", count)

# DESIGN THE IF-THEN RULES

CLASSES = ["unacc", "acc", "good", "vgood"]    
ATTR = {"buying": 0, "maint": 1, "doors": 2, "persons": 3,
        "lug_boot": 4, "safety": 5}

class Rule:
    def __init__(self, name, conditions, outcome):
        self.name = name
        self.conditions = conditions      
        self.outcome = outcome            
        self.weight = 1.0       

    def matches(self, record):
        return all(record[ATTR[a]] in values
                   for a, values in self.conditions.items())

    def __str__(self):
        parts = []
        for a, values in self.conditions.items():
            vals = "/".join(sorted(values))
            parts.append(f"{a}={vals}")
        return "IF " + " AND ".join(parts) + f" THEN {self.outcome}"


LOW_MED = {"low", "med"}
HIGH_VH = {"high", "vhigh"}

# ONE SHARED RULE SET FOR BOTH SYSTEMS
# both of the algorithms use these exact same rules.
# the priority system checks them in order.
# the weighted system adds the weights of all matching rules.

shared_rules = [
    # unacceptable rules: checked first because these describe strong reasons for rejecting a car.

    Rule("R1",  {"safety": {"low"}}, "unacc"),
    Rule("R2",  {"persons": {"2"}}, "unacc"),
    Rule("R3",  {"buying": {"vhigh"}, "maint": HIGH_VH}, "unacc"),
    Rule("R4",  {"maint": {"vhigh"}, "buying": HIGH_VH}, "unacc"),
    Rule("R5",  {"safety": {"med"}, "lug_boot": {"small"}}, "unacc"),
    Rule("R6",  {"buying": {"high"}, "maint": {"high"}}, "unacc"),

    # very good and good rules are checked before the broader acceptable rules so that a more specific positive rule can take priority.

    Rule("R7",  {"safety": {"high"}, "lug_boot": {"big"},
                 "persons": {"4", "5"}}, "vgood"),
    Rule("R8",  {"safety": {"high"}, "buying": LOW_MED,
                 "maint": LOW_MED, "lug_boot": {"med", "big"}}, "vgood"),
    Rule("R9",  {"safety": {"high"}, "buying": {"low"},
                 "maint": {"low", "med", "high"},
                 "lug_boot": {"big"}}, "vgood"),
    Rule("R10", {"safety": {"med"}, "lug_boot": {"big"},
                 "buying": LOW_MED, "maint": LOW_MED}, "good"),
    Rule("R11", {"safety": {"high"}, "lug_boot": {"small"},
                 "buying": LOW_MED, "maint": LOW_MED}, "good"),
    Rule("R12", {"safety": {"med"}, "lug_boot": {"med"},
                 "buying": {"low"}, "maint": LOW_MED}, "good"),

    # acceptable rules are checked after the more specific classes.

    Rule("R13", {"safety": {"med", "high"}, "persons": {"4", "5"},
                 "buying": {"med", "high", "vhigh"},
                 "maint": {"med", "high"}}, "acc"),
    Rule("R14", {"safety": {"med", "high"}, "persons": {"4", "5"},
                 "buying": {"low"}, "maint": {"high"}}, "acc"),
    Rule("R15", {"safety": {"med"}, "lug_boot": {"med"},
                 "buying": {"med", "high"}}, "acc"),
]


# CALCULATE RULE WEIGHTS FROM TRAINING DATA
# weight = confidence = (training records where the rule fires AND the class is correct) / (training records where the rule fires).
# this is a statistic of the training data, not a trained classifier: the rules themselves are still written by hand.

def calculate_weights(rules, training_records):
    for rule in rules:
        fired = [r for r in training_records if rule.matches(r)]
        correct = [r for r in fired if r[6] == rule.outcome]
        rule.weight = len(correct) / len(fired) if fired else 0.0


# PRIORITY-BASED ALGORITHM (first matching shared rule wins)

def classify_priority(record, rules):
    """Return (predicted_class, [rules that decided])."""
    for rule in rules:                     
        if rule.matches(record):
            return rule.outcome, [rule.name]
    return "acc", ["default"]  


# WEIGHTED ALGORITHM  (sums the weights of every shared rule that fires)

def classify_weighted(record, rules):
    """Return (predicted_class, [rules that fired])."""
    scores = {c: 0.0 for c in CLASSES}
    fired = []
    for rule in rules:
        if rule.matches(record):
            scores[rule.outcome] += rule.weight
            fired.append(rule.name)

    if not fired:                          
        return "acc", ["default"]

    best = max(CLASSES, key=lambda c: (scores[c], -CLASSES.index(c)))
    return best, fired


# Check rule conflicts and tied scores in the weighted system

def check_weighted_conflicts(records, rules):
    multiple_rules = 0
    different_classes = 0
    tied_scores = 0

    for record in records:
        fired = [rule for rule in rules if rule.matches(record)]

        if len(fired) > 1:
            multiple_rules += 1

        outcomes = set(rule.outcome for rule in fired)

        if len(outcomes) > 1:
            different_classes += 1

        if fired:
            scores = {c: 0.0 for c in CLASSES}

            for rule in fired:
                scores[rule.outcome] += rule.weight

            highest_score = max(scores.values())

            winners = [c for c in CLASSES
                       if scores[c] == highest_score]

            if len(winners) > 1:
                tied_scores += 1

    print("\nWEIGHTED SYSTEM CONFLICT CHECK")
    print("--------------------------------")
    print("Records matching multiple rules:", multiple_rules)
    print("Records with different class votes:", different_classes)
    print("Records with tied highest scores:", tied_scores)


# TEST BOTH ALGORITHMS ON THE SAME TESTING RECORDS

calculate_weights(shared_rules, training_data)
check_weighted_conflicts(testing_data, shared_rules)

print("\nRULE COVERAGE")
print("-------------")

for rule in shared_rules:
    fired = [r for r in training_data if rule.matches(r)]
    correct = [r for r in fired if r[6] == rule.outcome]

    print(
        rule.name,
        "| Matched:", len(fired),
        "| Correct:", len(correct),
        "| Weight:", round(rule.weight, 3)
    )

def run_system(records, classifier, rules):
    actual, predicted, explanations = [], [], []
    for record in records:
        pred, why = classifier(record, rules)
        actual.append(record[6])
        predicted.append(pred)
        explanations.append(why)
    return actual, predicted, explanations


results = {}
for label, classifier, rules in [("Priority-based", classify_priority, shared_rules),
                                 ("Weighted", classify_weighted, shared_rules)]:
    results[label] = {
        "train": run_system(training_data, classifier, rules),
        "test":  run_system(testing_data, classifier, rules),
        "rules": rules,
    }

# EVALUATION METRICS

def confusion_matrix(actual, predicted):
    m = {a: {p: 0 for p in CLASSES} for a in CLASSES}
    for a, p in zip(actual, predicted):
        m[a][p] += 1
    return m

def accuracy(actual, predicted):
    return sum(a == p for a, p in zip(actual, predicted)) / len(actual)

def per_class_metrics(cm):
    out = {}
    for c in CLASSES:
        tp = cm[c][c]
        fp = sum(cm[a][c] for a in CLASSES if a != c)
        fn = sum(cm[c][p] for p in CLASSES if p != c)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) else 0.0)
        out[c] = {"precision": precision, "recall": recall, "f1": f1,
                  "support": tp + fn}
    return out

def interpretability(rules, explanations):
    n_rules = len(rules)

    avg_conditions = sum(len(r.conditions) for r in rules) / n_rules

    avg_fired = sum(len(e) for e in explanations) / len(explanations)

    default_use = sum(1 for e in explanations
                      if e == ["default"]) / len(explanations)

    return n_rules, avg_conditions, avg_fired, default_use


os.makedirs("results", exist_ok=True)
summary_rows = []

print("\n\nRESULTS (testing records)")
print("=========================")

for label, res in results.items():
    actual, predicted, explanations = res["test"]
    tr_actual, tr_predicted, _ = res["train"]

    cm = confusion_matrix(actual, predicted)
    pcm = per_class_metrics(cm)
    acc_test = accuracy(actual, predicted)
    acc_train = accuracy(tr_actual, tr_predicted)
    macro_f1 = sum(pcm[c]["f1"] for c in CLASSES) / len(CLASSES)
    n_rules, avg_cond, avg_fired, default_use = interpretability(res["rules"], explanations)

    print(f"\n{label.upper()} SYSTEM")
    print("-" * 30)
    print(f"Training accuracy : {acc_train:.4f}")
    print(f"Testing accuracy  : {acc_test:.4f}")
    print(f"Macro F1-score    : {macro_f1:.4f}")

    print("\nPer-class metrics:")
    print(f"{'class':<8}{'precision':>10}{'recall':>9}{'f1':>8}{'support':>9}")
    for c in CLASSES:
        m = pcm[c]
        print(f"{c:<8}{m['precision']:>10.3f}{m['recall']:>9.3f}"
              f"{m['f1']:>8.3f}{m['support']:>9}")

    print("\nConfusion matrix (rows = actual, columns = predicted):")
    print(f"{'':<8}" + "".join(f"{c:>8}" for c in CLASSES))
    for a in CLASSES:
        print(f"{a:<8}" + "".join(f"{cm[a][p]:>8}" for p in CLASSES))

    print("\nInterpretability measures:")
    print(f"Number of rules                 : {n_rules}")
    print(f"Average conditions per rule     : {avg_cond:.2f}")
    print(f"Average rules activated per record : {avg_fired:.2f}")
    print(f"Decisions made by default rule  : {default_use:.1%}")

    summary_rows.append([label, n_rules, f"{avg_cond:.2f}", f"{avg_fired:.2f}",
                         f"{default_use:.4f}", f"{acc_train:.4f}",
                         f"{acc_test:.4f}", f"{macro_f1:.4f}"])

    tag = label.split("-")[0].lower()
    with open(f"results/confusion_matrix_{tag}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["actual \\ predicted"] + CLASSES)
        for a in CLASSES:
            w.writerow([a] + [cm[a][p] for p in CLASSES])

    with open(f"results/per_class_metrics_{tag}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "precision", "recall", "f1", "support"])
        for c in CLASSES:
            m = pcm[c]
            w.writerow([c, f"{m['precision']:.4f}", f"{m['recall']:.4f}",
                        f"{m['f1']:.4f}", m["support"]])

    # every test prediction together with the rule(s) that explain it
    with open(f"results/predictions_{tag}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(columns + ["predicted", "correct", "rules_used"])
        for rec, p, why in zip(testing_data, predicted, explanations):
            w.writerow(rec + [p, rec[6] == p, " + ".join(why)])

with open("results/summary.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["system", "n_rules", "avg_conditions_per_rule",
                "avg_rules_per_explanation", "default_rule_usage",
                "train_accuracy", "test_accuracy", "macro_f1"])
    w.writerows(summary_rows)

with open("results/rules.txt", "w") as f:
    f.write("PRIORITY-BASED RULES (checked in this order, first match wins)\n")
    for r in shared_rules:
        text = str(r) if r.conditions else f"ELSE THEN {r.outcome}"
        f.write(f"{r.name}: {text}\n")
    f.write("\nWEIGHTED RULES (all matching rules vote; weight = training confidence)\n")
    for r in shared_rules:
        f.write(f"{r.name} [w={r.weight:.3f}]: {r}\n")

print("\nLEARNED RULE WEIGHTS")
print("--------------------")
for r in shared_rules:
    print(f"{r.name:<4} w={r.weight:.3f}  {r}")


# Agreement and error analysis

_, pred_p, _ = results["Priority-based"]["test"]
_, pred_w, _ = results["Weighted"]["test"]
actual = results["Priority-based"]["test"][0]
agree = sum(p == w for p, w in zip(pred_p, pred_w)) / len(actual)
both_wrong = sum(p != a and w != a for p, w, a in zip(pred_p, pred_w, actual))
print(f"\nThe two systems agree on {agree:.1%} of testing records")
print(f"Records both systems misclassify: {both_wrong}")

with open("results/misclassified.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(columns + ["priority_pred", "weighted_pred"])
    for rec, p, wp in zip(testing_data, pred_p, pred_w):
        if p != rec[6] or wp != rec[6]:
            w.writerow(rec + [p, wp])

# example of an explanation (interpretability demonstration)
example = testing_data[0]
p_pred, p_why = classify_priority(example, shared_rules)
w_pred, w_why = classify_weighted(example, shared_rules)
print("\nEXAMPLE EXPLANATION")
print("-------------------")
print("Record:", dict(zip(columns[:6], example[:6])), "| actual:", example[6])
print("Priority  ->", p_pred, "because", p_why)
print("Weighted  ->", w_pred, "because", w_why)

print("\nAll results saved in the 'results' folder.")