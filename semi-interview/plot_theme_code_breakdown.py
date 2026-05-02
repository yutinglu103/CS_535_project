import os

os.environ.setdefault("MPLCONFIGDIR", "semi-interview/.matplotlib-cache")
os.environ.setdefault("XDG_CACHE_HOME", "semi-interview/.cache")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
os.makedirs(os.environ["XDG_CACHE_HOME"], exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


INPUT_CSV = "semi-interview/theme_code_counts.csv"
OUTPUT_DIR = "semi-interview/theme_code_breakdown_figures"


theme_display_names = {
    "Theme 1: Relevance Work": "Theme 1: Access & Relevance Work",
    "Theme 2: Recommendation Trust": "Theme 2: Recommendation Trust",
    "Theme 3: Application Friction": "Theme 3: Application Friction",
    "Theme 4: Background Constraints": "Theme 4: Background Constraints",
    "Theme 5: Workarounds": "Theme 5: User Workarounds",
}

theme_colors = {
    "Theme 1: Relevance Work": "#3F5F7F",
    "Theme 2: Recommendation Trust": "#5A8F7B",
    "Theme 3: Application Friction": "#B85C5C",
    "Theme 4: Background Constraints": "#8E6C8A",
    "Theme 5: Workarounds": "#C49A4A",
}


def save_theme_breakdown_charts():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df = pd.read_csv(INPUT_CSV)
    df = df[df["theme"] != "Other / not used in theme chart"].copy()

    for theme, group in df.groupby("theme", sort=False):
        group = group.sort_values("count", ascending=True)

        fig_height = max(4, 0.55 * len(group) + 1.4)
        plt.figure(figsize=(10, fig_height))

        color = theme_colors.get(theme, "#3F5F7F")
        plt.barh(group["cleaned_code"], group["count"], color=color)

        total = int(group["count"].sum())
        title = f"{theme_display_names.get(theme, theme)}\nTotal code mentions: {total}"
        plt.title(title, fontsize=16, weight="bold", pad=14)
        plt.xlabel("Code Mentions")
        plt.ylabel("")

        max_count = group["count"].max()
        for i, value in enumerate(group["count"]):
            plt.text(value + max_count * 0.02, i, str(int(value)), va="center", fontsize=11)

        plt.xlim(0, max_count * 1.18)
        plt.grid(axis="x", alpha=0.25)
        plt.tight_layout()

        safe_name = (
            theme_display_names.get(theme, theme)
            .lower()
            .replace("theme ", "theme_")
            .replace(": ", "_")
            .replace(" & ", "_and_")
            .replace(" ", "_")
        )
        output_path = os.path.join(OUTPUT_DIR, f"{safe_name}.png")
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close()

        print(f"Saved: {output_path}")


if __name__ == "__main__":
    save_theme_breakdown_charts()
