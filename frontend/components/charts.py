"""Simple Altair Charts for Helmet & NoHelmet Detection Analytics."""

from __future__ import annotations

import altair as alt
import pandas as pd


def build_helmet_counts_chart(helmet_detections: int, no_helmet_detections: int) -> alt.Chart:
    """Create a horizontal bar chart comparing Helmet vs NoHelmet detections."""
    df = pd.DataFrame(
        [
            {"Class": "Helmet", "Count": max(0, int(helmet_detections))},
            {"Class": "NoHelmet", "Count": max(0, int(no_helmet_detections))},
        ]
    )

    color_scale = alt.Scale(domain=["Helmet", "NoHelmet"], range=["#10B981", "#EF4444"])

    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6, size=32)
        .encode(
            x=alt.X(
                "Count:Q",
                title=None,
                axis=alt.Axis(
                    gridColor="rgba(148, 163, 184, 0.14)",
                    domainColor="rgba(148, 163, 184, 0.20)",
                    tickColor="rgba(148, 163, 184, 0.20)",
                    labelColor="#94A3B8",
                    format="d",
                ),
            ),
            y=alt.Y(
                "Class:N",
                sort=["Helmet", "NoHelmet"],
                title=None,
                axis=alt.Axis(labelColor="#E2E8F0", labelFontSize=12, domain=False, tickSize=0),
            ),
            color=alt.Color("Class:N", scale=color_scale, legend=None),
            tooltip=["Class:N", "Count:Q"],
        )
    )

    labels = bars.mark_text(
        align="left", baseline="middle", dx=6, color="#E2E8F0", fontSize=12, fontWeight="bold"
    ).encode(text="Count:Q")

    return (
        (bars + labels)
        .properties(
            title=alt.TitleParams(
                text="Helmet vs NoHelmet Detections (Frame-Level)",
                color="#F8FAFC",
                fontSize=15,
                anchor="start",
                offset=12,
            ),
            height=240,
            background="transparent",
        )
        .configure_view(strokeWidth=0)
    )


def build_violation_breakdown_chart(helmet_detections: int, no_helmet_detections: int) -> alt.Chart:
    """Create a clean donut chart comparing Helmet vs NoHelmet share."""
    df = pd.DataFrame(
        [
            {"Status": "Helmet", "Count": max(0, int(helmet_detections))},
            {"Status": "NoHelmet", "Count": max(0, int(no_helmet_detections))},
        ]
    )
    df = df[df["Count"] > 0]
    if df.empty:
        df = pd.DataFrame([{"Status": "No Detections Yet", "Count": 1}])
        color_scale = alt.Scale(domain=["No Detections Yet"], range=["#334155"])
    else:
        color_scale = alt.Scale(domain=["Helmet", "NoHelmet"], range=["#10B981", "#EF4444"])

    return (
        alt.Chart(df)
        .mark_arc(innerRadius=56, outerRadius=94, stroke="#080E1A", strokeWidth=2)
        .encode(
            theta=alt.Theta("Count:Q"),
            color=alt.Color(
                "Status:N",
                scale=color_scale,
                legend=alt.Legend(orient="bottom", title=None, labelColor="#CBD5E1", labelFontSize=11, columns=2),
            ),
            tooltip=["Status:N", "Count:Q"],
        )
        .properties(
            title=alt.TitleParams(
                text="Helmet Compliance Distribution",
                color="#F8FAFC",
                fontSize=15,
                anchor="start",
                offset=12,
            ),
            height=240,
            background="transparent",
        )
        .configure_view(strokeWidth=0)
    )
