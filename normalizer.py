import re
import pandas as pd
import csv

def to_camel_slug(text):
    words = re.sub(r"[^a-zA-Z0-9\s]", "", str(text)).split()
    return "".join(w.capitalize() for w in words)


#kolom image url tidak digunakan
df = pd.read_csv(
    "anime-dataset-2023.csv", 
    quoting=csv.QUOTE_MINIMAL, 
    on_bad_lines="skip"
).drop(columns=["Image URL"], errors="ignore")

df = df[pd.to_numeric(df["Score"], errors="coerce").notnull()]
df = df[pd.to_numeric(df["Episodes"], errors="coerce").notnull()]
df = df.head(150).copy()

#map
type_class_map = {
    "TV": "tvSeries",
    "Movie": "animeMovie",
    "OVA": "ova"
}
df["class_slug"] = df["Type"].map(lambda x: type_class_map.get(str(x).strip(), "anime"))

#normalize int
for int_col in ["Episodes", "Rank", "Popularity", "Favorites", "Scored By", "Members"]:
    df[int_col] = pd.to_numeric(df[int_col], errors="coerce").fillna(0).astype(int)

#data cleaning
string_cols = ["English name", "Other name", "Synopsis", "Aired", "Status", "Source", "Duration", "Rating"]
for col in string_cols:
    df[col] = df[col].apply(lambda x: "" if pd.isna(x) or str(x).strip() == "UNKNOWN" else str(x).strip())

#labelling
df["season_label"] = df["Premiered"].apply(
    lambda x: str(x).strip().title() if pd.notna(x) and str(x).strip() != "UNKNOWN" else ""
)
df["season_slug"] = df["season_label"].apply(lambda x: to_camel_slug(x) if x else "")

df.to_csv("anime_main.csv", index=False)

def explode_multi(col_name, out_file):
    rows = []
    for _, r in df.iterrows():
        val = str(r[col_name]).strip()
        if pd.notna(r[col_name]) and val != "UNKNOWN" and val != "":
            for item in val.split(","):
                slug = to_camel_slug(item)
                if slug:
                    rows.append({
                        "anime_id": r["anime_id"],
                        "slug": slug,
                        "label": item.strip()
                    })
    pd.DataFrame(rows).drop_duplicates().to_csv(out_file, index=False)

explode_multi("Genres", "anime_genres.csv")
explode_multi("Studios", "anime_studios.csv")
explode_multi("Producers", "anime_producers.csv")
explode_multi("Licensors", "anime_licensors.csv")
