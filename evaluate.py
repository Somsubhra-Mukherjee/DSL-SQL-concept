import json
import re
import pandas as pd


#################################################
# Extract first SQL query
#################################################

def extract_first_sql(text):
    if text is None:
        return ""

    # remove markdown
    text = text.replace("```sql", "")
    text = text.replace("```", "")

    match = re.search(
        r"(select[\s\S]*?;)",
        text,
        re.IGNORECASE
    )

    if match:
        return match.group(1).strip()

    return text.strip()


#################################################
# Normalize SQL
#################################################

def normalize_sql(sql):
    sql = sql.lower()

    sql = sql.replace("`", "")
    sql = sql.replace('"', "")
    sql = sql.replace(";", "")

    sql = re.sub(r"\s+", " ", sql)

    return sql.strip()


#################################################
# Exact Match
#################################################

def exact_match(pred, gt):
    pred = normalize_sql(pred)
    gt = normalize_sql(gt)

    return pred == gt


#################################################
# Structural Accuracy
#################################################

CLAUSES = [
    "select",
    "from",
    "where",
    "group by",
    "having",
    "order by",
    "limit",
    "join"
]


def structural_score(pred, gt):
    pred = pred.lower()
    gt = gt.lower()

    total = 0
    correct = 0

    for clause in CLAUSES:
        if clause in gt:
            total += 1

            if clause in pred:
                correct += 1

    if total == 0:
        return 1.0

    return correct / total


#################################################
# Hallucination Detection
#################################################

def is_hallucinated(text):
    text = text.lower()

    keywords = [
        "answer:",
        "explanation:",
        "output:",
        "theoretical:",
        "notes:",
        "related:",
        "here's",
        "here is",
        "let me know",
        "question:"
    ]

    for k in keywords:
        if k in text:
            return True

    return False


#################################################
# Average Generation Length
#################################################

def generation_length(text):
    return len(text.split())


#################################################
# Query Type Categorization
#################################################

def query_type(sql):
    sql = sql.lower()

    if " join " in sql:
        return "JOIN"

    if "group by" in sql:
        return "GROUP BY"

    if "order by" in sql:
        return "ORDER BY"

    if "between" in sql:
        return "BETWEEN"

    if " like " in sql:
        return "LIKE"

    if " in (" in sql:
        return "IN"

    if " avg(" in sql:
        return "AVG"

    if " sum(" in sql:
        return "SUM"

    if " min(" in sql:
        return "MIN"

    if " max(" in sql:
        return "MAX"

    if "select" in sql and sql.count("select") > 1:
        return "NESTED"

    return "SIMPLE"


#################################################
# Evaluate One Model
#################################################

def evaluate_model(results):

    total = len(results)

    em_correct = 0
    struct_total = 0
    hallucinations = 0
    total_length = 0

    query_stats = {}

    for ex in results:

        pred = extract_first_sql(
            ex["generated_sql"]
        )

        gt = ex["ground_truth"]

        #################################################
        # Exact Match
        #################################################

        em = exact_match(pred, gt)

        if em:
            em_correct += 1

        #################################################
        # Structural Accuracy
        #################################################

        struct_total += structural_score(pred, gt)

        #################################################
        # Hallucinations
        #################################################

        if is_hallucinated(ex["generated_sql"]):
            hallucinations += 1

        #################################################
        # Generation Length
        #################################################

        total_length += generation_length(
            ex["generated_sql"]
        )

        #################################################
        # Per Query Type
        #################################################

        qtype = query_type(gt)

        if qtype not in query_stats:
            query_stats[qtype] = {
                "correct": 0,
                "total": 0
            }

        query_stats[qtype]["total"] += 1

        if em:
            query_stats[qtype]["correct"] += 1

    #################################################
    # Final Metrics
    #################################################

    metrics = {
        "Exact Match (%)":
            round(100 * em_correct / total, 2),

        "Structural Accuracy (%)":
            round(100 * struct_total / total, 2),

        "Hallucination Rate (%)":
            round(100 * hallucinations / total, 2),

        "Average Generation Length":
            round(total_length / total, 2)
    }

    return metrics, query_stats


#################################################
# Relative Improvement
#################################################

def improvement(old, new):
    return round(
        ((new - old) / old) * 100,
        2
    )


#################################################
# MAIN
#################################################

with open("test_outputs.json", "r") as f:
    data = json.load(f)

models = {
    "Gemma3": data["gemma3_test"],
    "SQL-NL": data["sql_nl_test"],
    "SQL-DSL": data["sql_dsl_test"]
}

summary = {}

all_query_stats = {}

for model_name, results in models.items():

    metrics, qstats = evaluate_model(results)

    summary[model_name] = metrics
    all_query_stats[model_name] = qstats

#################################################
# Summary Table
#################################################

df = pd.DataFrame(summary).T

print("\n")
print("=" * 80)
print("OVERALL RESULTS")
print("=" * 80)
print(df)
print()

#################################################
# Improvement of DSL over NL
#################################################

nl_acc = summary["SQL-NL"]["Exact Match (%)"]
dsl_acc = summary["SQL-DSL"]["Exact Match (%)"]

print(
    f"Relative Improvement of DSL over NL: "
    f"{improvement(nl_acc, dsl_acc)}%"
)

#################################################
# Per Query Type
#################################################

print("\n")
print("=" * 80)
print("PER QUERY TYPE ACCURACY")
print("=" * 80)

query_types = set()

for m in all_query_stats:
    query_types.update(
        all_query_stats[m].keys()
    )

rows = []

for qt in sorted(query_types):

    row = {"Query Type": qt}

    for model_name in models:

        stats = all_query_stats[model_name]

        if qt in stats:

            c = stats[qt]["correct"]
            t = stats[qt]["total"]

            row[model_name] = round(
                100 * c / t,
                2
            )
        else:
            row[model_name] = 0

    rows.append(row)

qdf = pd.DataFrame(rows)

print(qdf)

#################################################
# Save Results
#################################################

df.to_csv(
    "overall_metrics.csv",
    index=True
)

qdf.to_csv(
    "query_type_metrics.csv",
    index=False
)

print("\nSaved:")
print("overall_metrics.csv")
print("query_type_metrics.csv")