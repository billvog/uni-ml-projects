"""
Υπολογιστική Νοημοσύνη και Μηχανική Μάθηση: Project 1

Όνομα: Βασίλης Βογιατζής

Σύνολο δεδομένων:
  UCI Student Performance Dataset
  Download: https://archive.ics.uci.edu/static/public/320/student+performance.zip

  Αποσυμπιέστε το αρχείο ZIP και τοποθετήστε το αρχείο 'student-mat.csv' στο 'data/student-mat.csv'

Βιβλιοθήκες: pandas, numpy, scikit-learn, matplotlib, seaborn
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import silhouette_score

"""
GLOBAL VARIABLES
"""

data_loaded = False
data_clustered = False
raw_df = None
normalized_data = None
feature_names = None
scaler = None
label_encoders = {}
kmeans_model = None
cluster_labels = None
knn_model = None
n_clusters = 0

"""
DATA LOADING AND PREPROCESSING
"""


def load_data(filepath="data/student-mat.csv"):
    global data_loaded, raw_df

    try:
        raw_df = pd.read_csv(filepath, sep=";")
        data_loaded = True
        print(f"\nDataset loaded successfuly: {len(raw_df)} students")
        print(f"Total features in dataset: {len(raw_df.columns)}")
        return True
    except Exception as e:
        print(f"Error loading data: {e}")
        return False


def preprocess_data():
    global normalized_data, feature_names, scaler, label_encoders

    if not data_loaded:
        print("Please load the data first")
        return False

    df = raw_df.copy()

    selected_features = [
        "age",
        "Medu",
        "Fedu",
        "traveltime",
        "studytime",
        "failures",
        "famrel",
        "freetime",
        "goout",
        "Dalc",
        "Walc",
        "health",
        "absences",
        "G1",
        "G2",
        "G3",
        "sex",
        "address",
        "schoolsup",
        "famsup",
        "paid",
        "activities",
        "higher",
        "internet",
        "romantic",
    ]

    categorical_cols = [
        "sex",
        "address",
        "schoolsup",
        "famsup",
        "paid",
        "activities",
        "higher",
        "internet",
        "romantic",
    ]

    for col in categorical_cols:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            label_encoders[col] = le

    feature_data = df[selected_features].values
    feature_names = selected_features

    scaler = StandardScaler()
    normalized_data = scaler.fit_transform(feature_data)

    print(
        f"Data preprocessed: {len(selected_features)} features selected and normalized"
    )

    return True


"""
CLUSTERING
"""


def perform_clustering(k=3):
    global kmeans_model, cluster_labels, n_clusters, data_clustered

    if normalized_data is None:
        print("Please preprocess data first")
        return False

    n_clusters = k

    kmeans_model = KMeans(n_clusters=k, random_state=42, n_init=10)
    cluster_labels = kmeans_model.fit_predict(normalized_data)

    if len(np.unique(cluster_labels)) > 1:
        score = silhouette_score(normalized_data, cluster_labels)
        print(f"Clustering complete with {k} clusters")
        print(f"Silhouette score: {score:.3f}")
    else:
        print(f"Cluster complete with {k} clusters")

    global knn_model
    knn_model = NearestNeighbors(n_neighbors=4, metric="euclidean")
    knn_model.fit(normalized_data)

    data_clustered = True
    print_cluster_summary()
    return True


def print_cluster_summary():
    if not data_clustered:
        return

    print("\n" + "=" * 60)
    print("CLUSTER SUMMARY")
    print("=" * 60)

    for i in range(n_clusters):
        count = np.sum(cluster_labels == i)
        percentage = count / len(cluster_labels) * 100
        print(f"Cluster {i}: {count} students ({percentage:.1f}%)")
    print("=" * 60)


def get_cluster_statistics():
    if not data_clustered:
        return None

    stats = {}
    important_features = ["age", "studytime", "failures", "absences", "G1", "G2", "G3"]

    for cluster_id in range(n_clusters):
        cluster_mask = cluster_labels == cluster_id
        cluster_data = raw_df[cluster_mask]

        stats[f"Cluster {cluster_id}"] = {
            "size": int(np.sum(cluster_mask)),
            "features": {},
        }

        for feature in important_features:
            if feature in cluster_data.columns:
                values = cluster_data[feature]
                stats[f"Cluster {cluster_id}"]["features"][feature] = {
                    "mean": float(values.mean()),
                    "std": float(values.std()),
                    "min": float(values.min()),
                    "max": float(values.max()),
                }

    return stats


def display_detailed_statistics():
    if not data_clustered:
        print("Please cluster data first")
        return

    stats = get_cluster_statistics()

    print("\n" + "=" * 70)
    print("DETAILED CLUSTER STATISTICS")
    print("=" * 70)

    for cluster_name, cluster_data in stats.items():
        print(f"\n{cluster_name}, ({cluster_data['size']} students):")
        print(f"\n  {'Feature':<12} {'Mean':>8} {'Std':>8} {'Min':>8} {'Max':>8}")
        print("  " + "-" * 50)

        for feature, feat_stats in cluster_data["features"].items():
            print(
                f"  {feature:<12} {feat_stats['mean']:8.2f} "
                f"{feat_stats['std']:8.2f} {feat_stats['min']:8.1f} "
                f"{feat_stats['max']:8.1f}"
            )

    print("\n" + "*" * 70)


"""
VISUALIZATION
"""


def visualize_clusters():
    if not data_clustered:
        print("Please cluster data first")
        return

    print("\n" + "=" * 60)
    print("GENERATING VISUALIZATIONS")
    print("=" * 60)
    print("Close each plot window to see the next one...")

    sns.set_style("darkgrid")
    colors = sns.color_palette("husl", n_clusters)

    plt.figure(figsize=(10, 6))
    cluster_sizes = [np.sum(cluster_labels == i) for i in range(n_clusters)]
    cluster_names = [f"Cluster {i}" for i in range(n_clusters)]
    bars = plt.bar(cluster_names, cluster_sizes, color=colors)

    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2.0,
            height,
            f"{int(height)}",
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    plt.xlabel("Cluster", fontsize=12, fontweight="bold")
    plt.ylabel("Number of Students", fontsize=12, fontweight="bold")
    plt.title("Student Distribution Across Clusters", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 6))
    stats = get_cluster_statistics()
    cluster_names = []
    means = []
    stds = []

    for cluster_name, cluster_data in stats.items():
        if "G3" in cluster_data["features"]:
            cluster_names.append(cluster_name)
            means.append(cluster_data["features"]["G3"]["mean"])
            stds.append(cluster_data["features"]["G3"]["std"])

    bars = plt.bar(
        range(len(cluster_names)), means, yerr=stds, capsize=5, color=colors, alpha=0.8
    )

    for i, bar in enumerate(bars):
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2.0,
            height,
            f"{means[i]:.2f}",
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    plt.xlabel("Cluster", fontsize=12, fontweight="bold")
    plt.ylabel("Final Grade (G3)", fontsize=12, fontweight="bold")
    plt.title("Final Grade Comparison Across Clusters", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.show()

    fit, axes = plt.subplots(1, 3, figsize=(15, 5))
    grade_cols = ["G1", "G2", "G3"]
    grade_names = ["Period 1", "Period 2", "Final Grade"]

    for idx, (col, name) in enumerate(zip(grade_cols, grade_names)):
        data_by_cluster = []
        for i in range(n_clusters):
            cluster_mask = cluster_labels == i
            data_by_cluster.append(raw_df[cluster_mask][col].values)

        bp = axes[idx].boxplot(
            data_by_cluster,
            tick_labels=[f"C{i}" for i in range(n_clusters)],
            patch_artist=True,
            showmeans=True,
        )

        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)

        axes[idx].set_xlabel("Cluster", fontsize=11, fontweight="bold")
        axes[idx].set_ylabel("Grade", fontsize=11, fontweight="bold")
        axes[idx].set_title(name, fontsize=12, fontweight="bold")
        axes[idx].grid(axis="y", alpha=0.3)

    plt.suptitle(
        "Grade Distributions Across Clusters", fontsize=14, fontweight="bold", y=1.02
    )
    plt.tight_layout()
    plt.show()

    print("Visualizations complete")


"""
SIMILARITY SEARCH
"""


def encode_new_student(student_data):
    feature_vector = []

    for feature in feature_names:
        value = student_data.get(feature, 0)

        if feature in label_encoders:
            try:
                value = label_encoders[feature].transform([str(value)])[0]
            except ValueError:
                value = 0

        feature_vector.append(value)

    feature_vector = np.array(feature_vector).reshape(1, -1)
    normalized = scaler.transform(feature_vector)

    return normalized[0]


def find_similar_students(new_student_features):
    if knn_model is None:
        print("Please cluster data first")
        return None, None

    new_student_features = new_student_features.reshape(1, -1)
    distances, indices = knn_model.kneighbors(new_student_features)

    return distances[0][1:4], indices[0][1:4]


def display_similar_students(indices, distances):
    print("\n" + "=" * 70)
    print("TOP 3 MOST SIMILAR STUDENTS")
    print("=" * 70)

    for i, (idx, dist) in enumerate(zip(indices, distances), 1):
        student = raw_df.iloc[idx]

        print(f"\n{i}. Student #{idx} (Distance: {dist:.4f})")
        print(f"   Age: {student['age']}, Sex: {student['sex']}")
        print(
            f"   Study Time: {student['studytime']}/4, Failures {student['failures']}"
        )
        print(f"   Absences: {student['absences']}")
        print(
            f"   Grades - G1: {student['G1']}, G2: {student['G2']}, G3: {student['G3']}"
        )
        print(
            f"   Higher education: {student['higher']}, Internet: {student['internet']}"
        )

    print("=" * 70)


def enter_new_student():
    if not data_clustered:
        print("Please cluster data first")
        return

    print("\n" + "=" * 70)
    print("ENTER NEW STUDENT DATA")
    print("=" * 70)

    student_data = {}

    try:
        student_data["age"] = int(input("Age: "))
        student_data["sex"] = input("Sex (M/F): ")

        print("\nEducation levels: 0=none, 1=primary, 2=5th-9th, 3=secondary, 4=higher")
        student_data["Medu"] = int(input("Mother's education (0-4): "))
        student_data["Fedu"] = int(input("Fathers's education (0-4): "))

        student_data["traveltime"] = int(
            input("Travel time (1-4, 1<=15min, 4>=60min): ")
        )
        student_data["studytime"] = int(input("Study time (1-4, 1<=2h, 4>=10h): "))
        student_data["failures"] = int(input("Past failures (0-4): "))

        print("\nRatings (1-5):")
        student_data["famrel"] = int(input("Family relations (1-5): "))
        student_data["freetime"] = int(input("Free time (1-5): "))
        student_data["goout"] = int(input("Going out (1-5): "))
        student_data["Dalc"] = int(input("Workday alcohol (1-5): "))
        student_data["Walc"] = int(input("Weekend alcohol (1-5): "))
        student_data["health"] = int(input("Health (1-5): "))
        student_data["absences"] = int(input("Absences (1-5): "))

        print("\nGrades (0-20):")
        student_data["G1"] = int(input("Period 1 grade: "))
        student_data["G2"] = int(input("Period 2 grade: "))
        student_data["G3"] = int(input("Final grade: "))

        print("\nYes/no questions")
        student_data["address"] = input("Urban area? (U/R): ")
        student_data["schoolsup"] = input("School support? (yes/no): ")
        student_data["famsup"] = input("Family support? (yes/no): ")
        student_data["paid"] = input("Paid classes? (yes/no): ")
        student_data["activities"] = input("Activities (yes/no): ")
        student_data["higher"] = input("Wants higher edu? (yes/no): ")
        student_data["internet"] = input("Internet at home? (yes/no): ")
        student_data["romantic"] = input("Romantic relationship? (yes/no): ")

    except (ValueError, KeyboardInterrupt):
        print("\nInvalid input")
        return

    print("\nProcessing...")
    new_features = encode_new_student(student_data)

    cluster = kmeans_model.predict(new_features.reshape(1, -1))[0]
    print(f"\nThis student belongs to: CLUSTER {cluster}")

    distances, indices = find_similar_students(new_features)
    if distances is not None:
        display_similar_students(indices, distances)

        avg_g3 = np.mean([raw_df.iloc[idx]["G3"] for idx in indices])
        print(f"\nAverage final grade of similar students: {avg_g3:.1f}")
        print(f"New student's final grace: {student_data['G3']}")


"""
MAIN MENU
"""


def display_menu():
    print("\n" + "=" * 70)
    print("MENU")
    print("=" * 70)
    print("1. Load and Cluster Student Data")
    print("2. View Cluster Statistics (text)")
    print("3. View Cluster Visualizations (graphical)")
    print("4. Enter New Student Data")
    print("5. Exit")
    print("=" * 70)


def main():
    print("\n" + "=" * 70)
    print("STUDENT PERFORMANCE CLUSTERING")
    print("=" * 70)

    while True:
        display_menu()

        try:
            choice = input("\nEnter your choice (1-5): ").strip()

            if choice == "1":
                print("\n" + "-" * 70)
                print("LOADING AND CLUSTERING")
                print("-" * 70)

                if load_data():
                    if preprocess_data():
                        while True:
                            try:
                                k = int(input("\nEnter number of clusters (2-10): "))
                                if 2 <= k <= 10:
                                    break
                                print("Please enter a number between 2 and 10")
                            except ValueError:
                                print("Invalid input. Please enter a number.")

                        perform_clustering(k)

            elif choice == "2":
                display_detailed_statistics()

            elif choice == "3":
                visualize_clusters()

            elif choice == "4":
                enter_new_student()

            elif choice == "5":
                break

            else:
                print("\nInvalid choice. Please enter 1-5.")
        except KeyboardInterrupt:
            print("\n\nExiting...")
            break
        except Exception as e:
            print(f"\nAn error occurred: {e}")


if __name__ == "__main__":
    main()
