# app.py
# dashboard for the Mars terrain model:  streamlit run app.py

import os
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from PIL import Image
import visualize
from analyse import load_model, predict, find_hazards, risk_score

# purple and grey: soil, bedrock, sand, big rock
visualize.colors = np.array([[214, 204, 245], [130, 130, 142],
                             [150, 90, 245], [70, 20, 140]], dtype=np.uint8)

st.set_page_config(page_title="Olympus Vision", page_icon="logo.svg", layout="wide")


@st.cache_resource      # load the model only once
def get_model():
    return load_model()


st.image("logo.svg", width=90)
st.title("OLYMPUS VISION")
st.write("Terrain mapping for Mars rover photos")

tab1, tab2, tab3 = st.tabs(["Analyse", "Test results", "About"])

with tab1:
    uploaded = st.file_uploader("Upload image", type=["png", "jpg", "jpeg"])
    sample = st.selectbox("Or pick a sample photo", sorted(os.listdir("examples")))

    if st.button("Analyse terrain", type="primary"):
        if uploaded:
            photo = Image.open(uploaded)
        else:
            photo = Image.open("examples/" + sample)

        small, guess = predict(get_model(), photo)
        grey = np.stack([small, small, small], axis=2)
        hazard_map, regions = find_hazards(guess)

        col1, col2, col3 = st.columns(3)
        col1.image(small, caption="Photo", width="stretch")
        col2.image(visualize.overlay(grey, guess), caption="Terrain", width="stretch")
        col3.image(visualize.overlay(grey, hazard_map), caption="Hazards", width="stretch")
        st.write("Light purple = soil, grey = bedrock, violet = sand, dark purple = big rock")

        fig, ax = plt.subplots(figsize=(6, 3))
        ax.bar(["soil", "bedrock", "sand", "big rock"], visualize.percentages(guess),
               color=visualize.colors / 255)
        ax.set_ylabel("% of image")
        st.pyplot(fig)
        plt.close(fig)

        st.write("Experimental risk score:", risk_score(guess))
        st.write("Flagged regions (sand or big rock):", len(regions))
        st.caption("This is not a safety prediction.")

with tab2:
    st.markdown("""
Scored on 322 photos labelled by experts. min3 (all 3 experts agree) is the main number.

| Labels | mIoU | soil | bedrock | sand | big rock |
|---|---|---|---|---|---|
| min3 | 0.762 | 0.974 | 0.924 | 0.941 | 0.211 |
| min2 | 0.699 | 0.947 | 0.859 | 0.905 | 0.083 |
| min1 | 0.652 | 0.902 | 0.786 | 0.830 | 0.091 |
""")

with tab3:
    st.markdown("""
## About this project
Olympus Vision looks at a photo from NASA's Curiosity rover and decides, for every pixel,
whether the ground is soil, bedrock, sand or big rock.

**How it works**
1. The photo is made greyscale and resized to 256 x 256.
2. A small U-Net (483,204 weights) built with PyTorch labels every pixel.
3. Sand and big rock regions of at least 100 pixels are flagged as hazards.

**Training:** 14,446 photos from the AI4Mars dataset, 40 epochs, with extra weight on rare classes.
Validation mIoU was 0.771.

**Limitations**
- Big rock is unreliable: Some guesses may be wrong.
- Parts of the rover can be wrongly marked.
- The risk score is an experiment, not a safety predictionof the terrain.
- The test photos were scored twice, once before the final round of training.

Data: NASA/JPL AI4Mars v0.6 (CC BY 4.0). Not affiliated with NASA.
- Creator : Abhyuday Rai 
- Email : abhyudayrai249@gmail.com

""")
