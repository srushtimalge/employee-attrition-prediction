import os
import json
import joblib
import pandas as pd
import numpy as np
from flask import Flask, request, render_template, jsonify, send_file
import shap
import plotly
import plotly.graph_objs as go
import pdfkit
import io

app = Flask(__name__)

# Load model, scaler, encoder
model = joblib.load("final_model.pkl")
scaler = joblib.load("scaler.pkl")
encoder = joblib.load("encoder.pkl")

with open("models/categorical_columns.json") as f:
    CATEGORICAL_FEATURES = json.load(f)
with open("models/numerical_columns.json") as f:
    NUMERIC_FEATURES = json.load(f)
with open("models/all_feature_names.json") as f:
    ALL_FEATURE_NAMES = json.load(f)

explainer = shap.TreeExplainer(model)


def preprocess_input(data_dict):
    df = pd.DataFrame([data_dict])
    for col in NUMERIC_FEATURES:
        if col not in df:
            df[col] = 0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    for col in CATEGORICAL_FEATURES:
        if col not in df:
            df[col] = "Unknown"
        df[col] = df[col].astype(str)
    X_num = scaler.transform(df[NUMERIC_FEATURES])
    X_cat = encoder.transform(df[CATEGORICAL_FEATURES])
    X_processed = np.hstack([X_num, X_cat])
    return pd.DataFrame(X_processed, columns=ALL_FEATURE_NAMES)


def make_conclusions(probability, top_features):
    conclusions = []
    if probability > 0.75:
        conclusions.append("Employee displays a high risk of attrition; immediate retention actions recommended.")
        conclusions.append("Urgent focus required on improving workplace environment to mitigate risks.")
    elif probability > 0.5:
        conclusions.append("Moderate attrition risk detected; proactive engagement and monitoring advised.")
        conclusions.append("Address identified employee concerns to prevent escalation.")
    else:
        conclusions.append("Low attrition risk; continue strengthening employee satisfaction and engagement.")
        conclusions.append("Maintain supportive workplace practices that contribute to retention.")

    feature_dict = {feat["feature"]: feat["shap_value"] for feat in top_features}

    if any(feat in feature_dict for feat in ["JobSatisfactionScore", "EmployeeEngagementScore"]):
        if feature_dict.get("JobSatisfactionScore", 0) < 0 or feature_dict.get("EmployeeEngagementScore", 0) < 0:
            conclusions.append("Low job satisfaction or employee engagement detected; workplace culture improvements needed.")
            conclusions.append("Consider employee recognition programs and feedback channels.")

    if "WorkLifeBalanceScore" in feature_dict and feature_dict["WorkLifeBalanceScore"] < 0:
        conclusions.append("Poor work-life balance is a significant attrition driver; evaluate flexible work policies.")
    if "OverTime" in feature_dict and feature_dict["OverTime"] > 0:
        conclusions.append("Excessive overtime is increasing attrition risk; reduce workload where feasible.")

    if "MonthlyIncome" in feature_dict and feature_dict["MonthlyIncome"] < 0:
        conclusions.append("Compensation may be below market expectations; consider salary reviews.")

    if "YearsSinceLastPromotion" in feature_dict and feature_dict["YearsSinceLastPromotion"] > 0:
        conclusions.append("Lack of recent promotion or career advancement opportunities may lead to dissatisfaction.")

    if "ManagerSatisfactionScore" in feature_dict and feature_dict["ManagerSatisfactionScore"] < 0:
        conclusions.append("Managerial dissatisfaction detected; consider leadership development.")

    if "EnvironmentSatisfactionScore" in feature_dict and feature_dict["EnvironmentSatisfactionScore"] < 0:
        conclusions.append("Work environment concerns impacting retention; review and improve workplace conditions.")

    return conclusions


def generate_recommendations(top_features, probability):
    recs = []
    feature_dict = {feat["feature"]: feat["shap_value"] for feat in top_features}

    if feature_dict.get("OverTime", 0) > 0:
        recs.append("Review and reduce excessive overtime to prevent employee burnout.")

    if feature_dict.get("JobSatisfactionScore", 0) < 0:
        recs.append("Develop initiatives to boost job satisfaction, such as employee recognition and career development.")

    if feature_dict.get("WorkLifeBalanceScore", 0) < 0:
        recs.append("Implement flexible working arrangements and promote work-life balance programs.")

    if feature_dict.get("MonthlyIncome", 0) < 0:
        recs.append("Ensure competitive compensation by conducting market salary benchmarking.")

    if feature_dict.get("YearsSinceLastPromotion", 0) > 0:
        recs.append("Establish transparent pathways for promotions and professional growth.")

    if feature_dict.get("EmployeeEngagementScore", 0) < 0:
        recs.append("Increase employee engagement opportunities through surveys and participative decision-making.")

    if feature_dict.get("ManagerSatisfactionScore", 0) < 0:
        recs.append("Provide leadership training to improve manager-employee relationships.")

    if feature_dict.get("EnvironmentSatisfactionScore", 0) < 0:
        recs.append("Enhance workplace conditions to promote a positive environment.")

    if probability > 0.75 and not recs:
        recs.append("High attrition risk detected; immediate tailored HR intervention recommended.")

    if not recs:
        recs.append("Continue monitoring employee sentiment and retention; no immediate interventions suggested.")

    return recs


def create_probability_chart(proba, model_classes, min_height=4):
    class_map = {c: p for c, p in zip(model_classes, proba)}
    labels, values, display_values = [], [], []
    colors = []
    if 0 in class_map or "No" in class_map:
        labels.append("No Attrition")
        val = class_map.get(0, class_map.get("No", 0)) * 100
        display_val = max(val, min_height) if val > 0 else 0
        values.append(display_val)
        display_values.append(val)
        colors.append("#22c55e")
    if 1 in class_map or "Yes" in class_map:
        labels.append("Attrition")
        val = class_map.get(1, class_map.get("Yes", 0)) * 100
        display_val = max(val, min_height) if val > 0 else 0
        values.append(display_val)
        display_values.append(val)
        colors.append("#ef4444")
    if not labels:
        labels = [str(k) for k in model_classes]
        values = [max(v * 100, min_height) if v > 0 else 0 for v in proba]
        display_values = [v * 100 for v in proba]
        colors = ["#22c55e", "#ef4444"][: len(values)]
    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=values,
                marker_color=colors[: len(values)],
                text=[f"{v:.1f}%" for v in display_values],
                textposition="outside",
                cliponaxis=False,
            )
        ]
    )
    fig.update_layout(
        yaxis_title="Probability (%)",
        yaxis=dict(range=[0, 100]),
        margin=dict(l=40, r=40, t=40, b=40),
        title="Attrition Probability",
        template="plotly_white",
    )
    return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)


def create_shap_bar_chart(features, shap_values):
    colors = ["#ef4444" if v < 0 else "#22c55e" for v in shap_values]
    fig = go.Figure(
        data=[go.Bar(x=shap_values, y=features, marker_color=colors, orientation="h")]
    )
    fig.update_layout(
        margin=dict(l=150, r=40, t=40, b=40),
        title="Top Influential Features (SHAP values)",
        xaxis_title="SHAP Value",
        template="plotly_white",
        yaxis=dict(autorange="reversed"),
    )
    return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)


def create_shap_summary_chart(processed):
    shap_values = explainer.shap_values(processed)
    vals = (
        np.abs(shap_values[1]).mean(0)
        if isinstance(shap_values, list) and len(shap_values) > 1
        else np.abs(shap_values).mean(0)
    )
    top_idx = np.argsort(vals)[-10:][::-1]
    top_feats = [processed.columns[i] for i in top_idx]
    top_vals = vals[top_idx]
    colors = ["#22c55e" for _ in top_vals]
    fig = go.Figure(
        data=[go.Bar(x=top_vals, y=top_feats, orientation="h", marker_color=colors)]
    )
    fig.update_layout(
        title="Top 10 Features (Mean |SHAP|)",
        yaxis=dict(autorange="reversed"),
        template="plotly_white",
        margin=dict(l=150, r=40, t=50, b=40),
    )
    return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)


def create_interactive_shap_waterfall(feature_names, shap_values, expected_value):
    abs_shap = np.abs(shap_values)
    sorted_idx = np.argsort(abs_shap)[::-1]
    sorted_features = [feature_names[i] for i in sorted_idx]
    sorted_vals = shap_values[sorted_idx]

    measures = ["total"] + ["relative"] * len(sorted_vals)
    y_vals = [expected_value] + sorted_vals.tolist()
    x_labels = ["Base value"] + sorted_features

    base_color = "blue"
    decrease_color = "red"
    increase_color = "green"

    colors = [base_color] + [
        increase_color if val > 0 else decrease_color for val in sorted_vals
    ]

    fig = go.Figure(
        go.Waterfall(
            measure=measures,
            y=y_vals,
            x=x_labels,
            decreasing={"marker": {"color": decrease_color}},
            increasing={"marker": {"color": increase_color}},
            totals={"marker": {"color": base_color}},
        )
    )

    fig.update_layout(
        title="SHAP Waterfall Explanation (Interactive)",
        waterfallgap=0.3,
        yaxis_title="Model Output",
        template="plotly_white",
        height=450,
        margin=dict(l=50, r=50, t=70, b=50),
    )

    return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)


def generate_narrative(prediction, probability, top_features):
    if probability > 0.75:
        risk_level = "high risk"
    elif probability > 0.5:
        risk_level = "moderate risk"
    else:
        risk_level = "low risk"

    narrative = f"The employee is at {risk_level} of attrition with a probability of {probability*100:.1f}%. "
    key_factors = top_features[:5]
    factors_str = ", ".join(
        f"{feat['feature']} (impact: {feat['shap_value']:.2f})" for feat in key_factors
    )
    narrative += f"Key factors influencing this prediction include: {factors_str}."
    return narrative


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.form.to_dict()
        processed = preprocess_input(data)

        prediction = model.predict(processed)[0]
        proba_raw = model.predict_proba(processed)[0]

        prob_chart_json = create_probability_chart(proba_raw, model.classes_, min_height=4)

        shap_exp = explainer(processed)
        shap_vals = shap_exp.values[0]
        expected_val = shap_exp.base_values[0]

        feats_df = pd.DataFrame({"feature": processed.columns, "shap_value": shap_vals})
        feats_df["abs_shap"] = feats_df["shap_value"].abs()
        top_feats_df = feats_df.sort_values(by="abs_shap", ascending=False).head(10).drop(columns=["abs_shap"])
        top_features = top_feats_df[["feature", "shap_value"]].to_dict(orient="records")

        class_list = list(model.classes_)
        positive_prob = (
            proba_raw[class_list.index(1)]
            if 1 in class_list
            else proba_raw[class_list.index("Yes")]
            if "Yes" in class_list
            else proba_raw[0]
        )

        recommendations = generate_recommendations(top_features, positive_prob)
        conclusions = make_conclusions(positive_prob, top_features)
        narrative = generate_narrative(prediction, positive_prob, top_features)

        shap_waterfall_json = create_interactive_shap_waterfall(list(processed.columns), shap_vals, expected_val)
        shap_bar_chart_json = create_shap_bar_chart([f["feature"] for f in top_features], [f["shap_value"] for f in top_features])
        shap_summary_chart_json = create_shap_summary_chart(processed)

        return render_template(
            "result.html",
            prediction="Yes" if prediction == 1 else "No",
            probability=round(float(positive_prob), 4),
            top_features=top_features,
            features=data,
            recommendations=recommendations,
            conclusions=conclusions,
            narrative=narrative,
            prob_chart_json=prob_chart_json,
            shap_bar_chart_json=shap_bar_chart_json,
            shap_summary_chart_json=shap_summary_chart_json,
            shap_waterfall_json=shap_waterfall_json,
        )
    except Exception as e:
        print(f"Error in /predict: {str(e)}")
        return f"<h3>Error: {str(e)}</h3>", 500


@app.route("/simulate", methods=["POST"])
def simulate():
    try:
        input_data = request.get_json()
        if not isinstance(input_data, dict):
            return jsonify({"error": "Invalid input format"}), 400

        processed = preprocess_input(input_data)

        prediction = model.predict(processed)[0]
        proba_raw = model.predict_proba(processed)[0]

        shap_exp = explainer(processed)
        shap_vals = shap_exp.values[0]
        expected_val = shap_exp.base_values[0]

        feats_df = pd.DataFrame({"feature": processed.columns, "shap_value": shap_vals})
        feats_df["abs_shap"] = feats_df["shap_value"].abs()
        top_feats_df = feats_df.sort_values(by="abs_shap", ascending=False).head(10).drop(columns=["abs_shap"])
        top_features = top_feats_df[["feature", "shap_value"]].to_dict(orient="records")

        class_list = list(model.classes_)
        positive_prob = (
            proba_raw[class_list.index(1)]
            if 1 in class_list
            else proba_raw[class_list.index("Yes")]
            if "Yes" in class_list
            else proba_raw[0]
        )

        conclusions = make_conclusions(positive_prob, top_features)
        recommendations = generate_recommendations(top_features, positive_prob)
        narrative = generate_narrative(prediction, positive_prob, top_features)

        shap_waterfall_json = create_interactive_shap_waterfall(list(processed.columns), shap_vals, expected_val)
        prob_chart_json = create_probability_chart(proba_raw, model.classes_, min_height=4)
        shap_bar_chart_json = create_shap_bar_chart([f["feature"] for f in top_features], [f["shap_value"] for f in top_features])
        shap_summary_chart_json = create_shap_summary_chart(processed)

        return jsonify({
            "prediction": "Yes" if prediction == 1 else "No",
            "probability": round(float(positive_prob), 4),
            "conclusions": conclusions,
            "recommendations": recommendations,
            "narrative": narrative,
            "shap_waterfall_json": shap_waterfall_json,
            "prob_chart_json": prob_chart_json,
            "shap_bar_chart_json": shap_bar_chart_json,
            "shap_summary_chart_json": shap_summary_chart_json,
            "top_features": top_features,
        })
    except Exception as e:
        print(f"Error in /simulate: {str(e)}")
        return jsonify({"error": str(e)}), 500


@app.route("/export_pdf", methods=["POST"])
def export_pdf():
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No data for report"}), 400

        rendered = render_template("report_template.html", report=data)

        # Optional: Configure path to wkhtmltopdf if not in PATH
        # path_wkhtmltopdf = r'/usr/local/bin/wkhtmltopdf'
        # config = pdfkit.configuration(wkhtmltopdf=path_wkhtmltopdf)
        # pdf = pdfkit.from_string(rendered, False, configuration=config)

        pdf = pdfkit.from_string(rendered, False)  # Assuming wkhtmltopdf in PATH

        return send_file(
            io.BytesIO(pdf),
            mimetype='application/pdf',
            as_attachment=True,
            download_name='attrition_report.pdf'
        )
    except Exception as e:
        print(f"Error generating PDF: {str(e)}")
        return jsonify({"error": str(e)}), 500


@app.route("/export_excel", methods=["POST"])
def export_excel():
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No data for report"}), 400

        output = io.BytesIO()
        with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
            # Features input
            features_df = pd.DataFrame(list(data.get('features', {}).items()), columns=['Feature', 'Value'])
            features_df.to_excel(writer, sheet_name='Input Features', index=False)

            # Summary
            summary_df = pd.DataFrame({
                'Metric': ['Prediction', 'Probability', 'Narrative'],
                'Value': [data.get('prediction', ''), data.get('probability', ''), data.get('narrative', '')]
            })
            summary_df.to_excel(writer, sheet_name='Summary', index=False)

            # Recommendations
            recs_df = pd.DataFrame({'Recommendations': data.get('recommendations', [])})
            recs_df.to_excel(writer, sheet_name='Recommendations', index=False)

            # Conclusions
            concls_df = pd.DataFrame({'Conclusions': data.get('conclusions', [])})
            concls_df.to_excel(writer, sheet_name='Conclusions', index=False)

           
            output.seek(0)

        return send_file(
            output,
            mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            as_attachment=True,
            download_name="attrition_report.xlsx"
        )
    except Exception as e:
        print(f"Error generating Excel: {str(e)}")
        return jsonify({"error": str(e)}), 500


@app.route("/whatif")
def whatif():
    return render_template("whatif.html")


if __name__ == "__main__":
    app.run(debug=True)
