import numpy as np
import pandas as pd


def generate_student_performance(n_students: int = 1200, seed: int = 55) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    counties = ["Nairobi", "Kiambu", "Machakos", "Kisumu", "Nakuru", "Mombasa"]
    school_types = ["Public", "Private"]
    genders = ["Female", "Male"]

    student_ids = [f"STU-{i + 1:04d}" for i in range(n_students)]
    gender = rng.choice(genders, size=n_students, p=[0.51, 0.49])
    school_type = rng.choice(school_types, size=n_students, p=[0.65, 0.35])
    county = rng.choice(counties, size=n_students, p=[0.22, 0.18, 0.15, 0.15, 0.16, 0.14])

    # Attendance rate (%) and weekly study hours
    school_boost = np.where(school_type == "Private", 4.5, 0.0)
    attendance_rate = np.clip(
        rng.normal(loc=82.0, scale=10.0, size=n_students) + school_boost,
        45.0,
        100.0,
    ).round(1)

    study_hours = np.clip(
        rng.gamma(shape=3.2, scale=2.2, size=n_students) + np.where(school_type == "Private", 1.2, 0.0),
        0.5,
        28.0,
    ).round(1)

    # Inject a few high study-hour observations so IQR outlier checks find real points
    outlier_idx = rng.choice(n_students, size=10, replace=False)
    study_hours[outlier_idx] = rng.uniform(22.0, 30.0, size=10).round(1)

    # Subject scores (0 to 100) driven by attendance, study hours, and school type
    base_ability = (
        42.0
        + 0.24 * (attendance_rate - 75.0)
        + 1.35 * study_hours
        + np.where(school_type == "Private", 3.5, 0.0)
    )

    math_score = np.clip(base_ability + rng.normal(0, 9.5, size=n_students), 15.0, 100.0).round(1)
    english_score = np.clip(base_ability + rng.normal(1.5, 8.5, size=n_students), 15.0, 100.0).round(1)
    science_score = np.clip(base_ability + rng.normal(-0.5, 9.0, size=n_students), 15.0, 100.0).round(1)

    df_students = pd.DataFrame(
        {
            "student_id": student_ids,
            "gender": gender,
            "school_type": school_type,
            "county": county,
            "attendance_rate": attendance_rate,
            "study_hours": study_hours,
            "math_score": math_score,
            "english_score": english_score,
            "science_score": science_score,
        }
    )
    return df_students


def generate_duka_sales(n_rows: int = 800, seed: int = 2026) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    dates = pd.date_range("2026-01-01", "2026-06-30", freq="D")
    order_dates = rng.choice(dates, size=n_rows)

    branches = ["CBD Flagship", "Westgate", "Thika Road", "Kisumu Mall", "Nyali"]
    categories = ["Smartphones", "Audio & Wearables", "TV & Home Appliances", "Laptops & Accessories"]
    payment_methods = ["M-Pesa", "Card", "Cash"]

    unit_prices = {
        "Smartphones": (14000, 55000, 0.22),
        "Audio & Wearables": (1800, 12000, 0.34),
        "TV & Home Appliances": (18000, 85000, 0.24),
        "Laptops & Accessories": (6500, 75000, 0.20),
    }

    chosen_categories = rng.choice(categories, size=n_rows, p=[0.35, 0.25, 0.22, 0.18])
    chosen_branches = rng.choice(branches, size=n_rows, p=[0.28, 0.22, 0.18, 0.16, 0.16])
    chosen_payments = rng.choice(payment_methods, size=n_rows, p=[0.68, 0.20, 0.12])

    quantities = rng.integers(1, 5, size=n_rows)
    prices = np.zeros(n_rows)
    margins = np.zeros(n_rows)

    for cat, (low_p, high_p, base_margin) in unit_prices.items():
        mask = chosen_categories == cat
        count = mask.sum()
        prices[mask] = rng.integers(low_p, high_p, size=count)
        margins[mask] = np.clip(rng.normal(base_margin, 0.04, size=count), 0.08, 0.45)

    revenue = (prices * quantities).round(2)
    gross_profit = (revenue * margins).round(2)

    df_sales = pd.DataFrame(
        {
            "order_id": [f"ORD-{i + 1:05d}" for i in range(n_rows)],
            "order_date": pd.to_datetime(order_dates).strftime("%Y-%m-%d"),
            "branch": chosen_branches,
            "category": chosen_categories,
            "payment_method": chosen_payments,
            "quantity": quantities,
            "unit_price": prices.round(2),
            "revenue": revenue,
            "gross_profit": gross_profit,
        }
    )
    return df_sales.sort_values("order_date").reset_index(drop=True)


def main() -> None:
    students_df = generate_student_performance(n_students=1200, seed=55)
    students_df.to_csv("student_performance.csv", index=False)

    sales_df = generate_duka_sales(n_rows=800, seed=2026)
    sales_df.to_csv("duka_sales.csv", index=False)

    print("Generated student_performance.csv:", students_df.shape)
    print("Generated duka_sales.csv:", sales_df.shape)


if __name__ == "__main__":
    main()