
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from pathlib import Path


# Application configuration
st.set_page_config(

    page_title="Bangkok Airbnb Price Prediction",

    page_icon="🏠",

    layout="centered"

)


# Load model
MODEL_PATH = (
    Path(__file__).parent / "airbnb_model.pkl"
)


st.title(
    "Bangkok Airbnb Listing Price Prediction"
)


st.write(

    "An academic machine learning application "
    "for predicting Airbnb nightly asking prices "
    "in Bangkok, Thailand."

)


if not MODEL_PATH.exists():

    st.error(
        "Model file airbnb_model.pkl was not found."
    )

    st.stop()


try:

    bundle = joblib.load(MODEL_PATH)

except Exception as exc:

    st.error(
        f"Could not load model: {exc}"
    )

    st.stop()


pipeline = bundle['pipeline']

feature_columns = bundle['feature_columns']

options = bundle['categorical_options']


st.caption(

    f"Selected Model: {bundle['model_name']} | "
    f"Dataset: {bundle['dataset_snapshot']}"

)


st.info(

    "This application provides an estimated nightly "
    "listing price. Actual booking prices may differ."

)


with st.form("prediction_form"):

    st.subheader("Property Characteristics")

    c1, c2 = st.columns(2)


    with c1:

        accommodates = st.number_input(

            "Guests accommodated",

            min_value=1,

            max_value=30,

            value=2,

            step=1

        )


        bedrooms = st.number_input(

            "Bedrooms",

            min_value=0,

            max_value=30,

            value=1,

            step=1

        )


        beds = st.number_input(

            "Beds",

            min_value=0,

            max_value=50,

            value=1,

            step=1

        )


        bathroom_count = st.number_input(

            "Bathrooms",

            min_value=0.0,

            max_value=30.0,

            value=1.0,

            step=0.5

        )


        minimum_nights = st.number_input(

            "Minimum nights",

            min_value=1,

            max_value=365,

            value=1,

            step=1

        )


    with c2:

        number_of_reviews = st.number_input(

            "Number of reviews",

            min_value=0,

            max_value=100000,

            value=0,

            step=1

        )


        has_rating = st.checkbox(

            "This listing has a guest rating",

            value=True

        )


        review_scores_rating = st.slider(

            "Review rating",

            min_value=0.0,

            max_value=5.0,

            value=4.8,

            step=0.1,

            disabled=not has_rating

        )


        availability_365 = st.number_input(

            "Availability in next 365 days",

            min_value=0,

            max_value=365,

            value=180,

            step=1

        )


        host_superhost_label = st.selectbox(

            "Host is Superhost",

            ["No", "Yes"]

        )


    st.subheader("Listing Type and Location")


    room_type_options = options.get(

        "room_type",

        ["Entire home/apt", "Private room", "Shared room"]

    )


    property_type_options = options.get(

        "property_type",

        ["Entire condo"]

    )


    neighbourhood_options = options.get(

        "neighbourhood_cleansed",

        ["Unknown"]

    )


    room_type = st.selectbox(

        "Room Type",

        room_type_options

    )


    property_type = st.selectbox(

        "Property Type",

        property_type_options

    )


    neighbourhood_cleansed = st.selectbox(

        "Bangkok Neighbourhood",

        neighbourhood_options

    )


    c3, c4 = st.columns(2)


    with c3:

        latitude = st.number_input(

            "Latitude",

            min_value=-90.0,

            max_value=90.0,

            value=13.75,

            format="%.5f"

        )


    with c4:

        longitude = st.number_input(

            "Longitude",

            min_value=-180.0,

            max_value=180.0,

            value=100.50,

            format="%.5f"

        )


    submitted = st.form_submit_button(

        "Predict Nightly Price",

        type="primary"

    )


if submitted:

    input_row = {

        "accommodates": accommodates,

        "bedrooms": bedrooms,

        "beds": beds,

        "bathroom_count": bathroom_count,

        "minimum_nights": minimum_nights,

        "number_of_reviews": number_of_reviews,

        "review_scores_rating":

            review_scores_rating if has_rating else np.nan,

        "latitude": latitude,

        "longitude": longitude,

        "availability_365": availability_365,

        "room_type": room_type,

        "property_type": property_type,

        "neighbourhood_cleansed": neighbourhood_cleansed,

        "host_is_superhost":

            "t" if host_superhost_label == "Yes" else "f"

    }


    input_df = pd.DataFrame(

        [input_row]

    )[feature_columns]


    try:

        prediction_log = float(

            pipeline.predict(input_df)[0]

        )


        prediction = max(

            float(

                np.expm1(prediction_log)

            ),

            0.0

        )


        st.success(

            f"Estimated Nightly Asking Price: "
            f"THB {prediction:,.2f}"

        )


        st.caption(

            "This is an estimated listing price, "
            "not a guaranteed booking price."

        )


        with st.expander("See Submitted Input"):

            st.dataframe(

                input_df,

                use_container_width=True

            )


    except Exception as exc:

        st.error(
            f"Prediction failed: {exc}"
        )


st.divider()


st.caption(

    "IS388 Data Analysis – Week 13 | "
    "Bangkok Airbnb Price Prediction"

)
