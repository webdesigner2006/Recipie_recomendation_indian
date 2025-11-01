
import pandas as pd
import re
import streamlit as st
import numpy as np
from sklearn.preprocessing import MultiLabelBinarizer

# --- Global Helper Functions for Data Cleaning ---

def clean_ingredients(ingredients_str):
    """
    Cleans and tokenizes a string of ingredients.
    Converts to lowercase, removes common words/units, punctuation, and handles plurals heuristically.
    """
    if pd.isna(ingredients_str):
        return []

    # Split by common delimiters
    ingredients = re.split(r'[,\n]|\s+and\s+|\s+or\s+', ingredients_str.lower())

    # Define common words/units/descriptors to remove
    common_words = set([
        'a', 'an', 'the', 'to', 'of', 'for', 'with', 'in', 'fresh', 'dried', 'ground', 'powder',
        'chopped', 'diced', 'sliced', 'roughly', 'finely', 'large', 'small', 'medium', 'cup',
        'tablespoon', 'teaspoon', 'pinch', 'dash', 'clove', 'sprig', 'leaf', 'leaves', 'stalk',
        'garnish', 'piece', 'pieces', 'some', 'a little', 'hot', 'cold', 'warm', 'dry', 'wet',
        'light', 'dark', 'red', 'green', 'yellow', 'white', 'black', 'brown', 'golden',
        'about', 'as needed', 'to taste', 'optional', 'plus', 'extra', 'cut', 'into', 'and', 'or',
        'halved', 'quartered', 'whole', 'crushed', 'minced', 'peeled', 'mashed', 'grated',
        'boiled', 'roasted', 'fried', 'steamed', 'pureed', 'cooked', 'raw', 'unsalted', 'salted',
        'sweet', 'sour', 'bitter', 'creamy', 'thick', 'thin', 'soft', 'hard', 'ripe', 'unripe',
        'good', 'quality', 'clean', 'simple', 'basic', 'pure', 'plain', 'ready', 'from'
    ])

    cleaned = []
    for ing in ingredients:
        ing = ing.strip()
        if not ing:
            continue

        # Remove content in parentheses/brackets
        ing = re.sub(r'\s*\([^)]*\)\s*|\s*\[[^\]]*\]\s*', '', ing)
        ing = ing.strip()

        # Remove leading/trailing numbers and common units (e.g., "3 cups sugar" -> "sugar", "2 onions" -> "onions")
        ing = re.sub(r'^\d+\s*(?:grams|g|kilograms|kg|ml|milliliters|liters|l|cups|cup|tablespoons|tablespoon|teaspoons|teaspoon|oz|ounce|pounds|lb|packets|packet|bundles|bundle|pinches|pinch|dashes|dash|cloves|clove|sprigs|sprig|leaves|leaf|stalks|stalk|pieces|piece|units|unit|bunches|bunch|cans|can|bottles|bottle|jars|jar|bars|bar|grains|grain|sheets|sheet|strips|strip|slices|slice|sticks|stick|blobs|blob|rolls|roll|cubes|cube|scoops|scoop|drops|drop|balls|ball|links|link|teas|soup)\s*', '', ing)
        ing = re.sub(r'^\d+\W*\s*', '', ing) # Catches "2." or "2 "
        ing = ing.strip()

        words = ing.split()
        filtered_words = [word for word in words if word not in common_words]
        cleaned_ing = ' '.join(filtered_words).strip()

        # Simple plural removal (heuristic, not perfect, e.g., 'grass' -> 'gras')
        if len(cleaned_ing) > 2 and cleaned_ing.endswith('s') and not cleaned_ing.endswith('ss'):
            cleaned_ing = cleaned_ing[:-1]

        if cleaned_ing:
            cleaned.append(cleaned_ing)

    return sorted(list(set(cleaned))) # Remove duplicates and sort for consistency

def parse_time(time_str):
    """
    Parses a time string (e.g., "30 mins", "1 hour", "1 hour 30 mins", "30-45 mins")
    and converts it to total minutes (taking the maximum for ranges).
    """
    if pd.isna(time_str):
        return 0
    time_str = str(time_str).lower()

    # Handle ranges like "30-45 mins", "1-1.5 hours"
    range_match = re.search(r'(\d+(?:\.\d+)?)\s*[-\s]*(\d+(?:\.\d+)?)\s*(hour|min)s?', time_str)
    if range_match:
        val1 = float(range_match.group(1))
        val2 = float(range_match.group(2))
        unit = range_match.group(3)
        max_val = max(val1, val2)
        if unit == 'hour':
            return int(max_val * 60)
        else: # min
            return int(max_val)

    # Handle single values like "30 mins", "1 hour", "1 hour 30 mins"
    total_minutes = 0
    hours_match = re.search(r'(\d+)\s*hour', time_str)
    if hours_match:
        total_minutes += int(hours_match.group(1)) * 60

    mins_match = re.search(r'(\d+)\s*min', time_str)
    if mins_match:
        total_minutes += int(mins_match.group(1))

    # Handle implicit minutes (e.g., "30") if no unit found and value is small
    if total_minutes == 0:
        num_match = re.match(r'^(\d+)$', time_str.strip())
        if num_match:
            val = int(num_match.group(1))
            if val <= 500: # Assume it's minutes if it's just a number up to 500
                total_minutes = val

    return total_minutes

# --- 1. Data Loading and Preprocessing ---
@st.cache_data # Cache data loading for performance
def load_data(filepath="IndianFoodDataset.csv"):
    """
    Loads the dataset, cleans ingredients, and converts time columns.
    """
    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        st.error(f"Error: Dataset not found at '{filepath}'. Please ensure the CSV file is in the same directory.")
        st.stop() # Stop the app if data can't be loaded
    df.rename(columns={
    'TranslatedRecipeName': 'Recipe-Name',
    'TranslatedInstructions': 'Instructions',
    'image-url': 'Image_URL',
    'TotalTimeInMins': 'Total Time'
    }, inplace=True)
    # Ensure all required columns exist
    required_cols = [
        'Recipe-Name', 'Cleaned-Ingredients', 'Total Time',
        'Cuisine', 'Instructions', 'Image_URL'
    ]
    for col in required_cols:
        if col not in df.columns:
            st.error(f"Error: Missing required column '{col}' in the dataset. Please check your CSV file.")
            st.stop()

    df = df[required_cols].copy()

    # Apply cleaning functions
    df['Cleaned-Ingredients-List'] = df['Cleaned-Ingredients'].apply(clean_ingredients)
    
    
    # Calculate Total Time as sum of Prep and Cook Time, using existing Total Time if it's larger
    df['Total Time (min)'] = df['Total Time']

    # Filter out recipes with 0 total time or extremely high times (potential errors)
    df = df[df['Total Time (min)'] > 0]
    df = df[df['Total Time (min)'] < 1000] # Cap at ~16 hours (1000 mins) to remove outliers

    return df

# --- 3. Recipe Filtering and Ranking Logic ---

def recommend_recipes(df, user_ingredients_str, max_total_time, selected_cuisine, selected_mood):
    """
    Filters and ranks recipes based on user inputs.
    """
    user_ingredients_list = clean_ingredients(user_ingredients_str) # Use the global cleaning function

    # Filter 1: Time Constraint
    filtered_df = df[df['Total Time (min)'] <= max_total_time].copy()

    # Filter 2: Cuisine Preference
    if selected_cuisine != "Any":
        filtered_df = filtered_df[filtered_df['Cuisine'].astype(str) == selected_cuisine]

    if filtered_df.empty:
        return pd.DataFrame() # No recipes found after initial filters

    # Calculate Ingredient Overlap (Jaccard Similarity)
    if not user_ingredients_list: # If user provided no ingredients, Jaccard is not applicable for filtering
        filtered_df['jaccard_similarity'] = 0.0
    else:
        # Get all unique ingredients across filtered recipes and user input for MultiLabelBinarizer
        all_ingredients_in_scope = sorted(list(set([item for sublist in filtered_df['Cleaned-Ingredients-List'] for item in sublist] + user_ingredients_list)))
        
        if not all_ingredients_in_scope:
            filtered_df['jaccard_similarity'] = 0.0
        else:
            mlb = MultiLabelBinarizer(classes=all_ingredients_in_scope)

            # Transform recipe ingredients into binary vectors
            recipe_ingredients_encoded = mlb.fit_transform(filtered_df['Cleaned-Ingredients-List'])
            # Transform user ingredients into a binary vector
            user_ingredients_encoded = mlb.transform([user_ingredients_list])[0]

            jaccard_scores = []
            for recipe_ing_vec in recipe_ingredients_encoded:
                intersection = np.sum(np.minimum(recipe_ing_vec, user_ingredients_encoded))
                union = np.sum(np.maximum(recipe_ing_vec, user_ingredients_encoded))
                if union == 0:
                    jaccard_scores.append(0.0) # Avoid division by zero
                else:
                    jaccard_scores.append(intersection / union)

            filtered_df['jaccard_similarity'] = jaccard_scores

    # Mood-based Scoring
    def get_mood_score(row, mood):
        score = 0.0
        recipe_name = str(row['Recipe-Name']).lower() if pd.notna(row['Recipe-Name']) else ""
        cuisine = str(row['Cuisine']).lower() if pd.notna(row['Cuisine']) else ""
        ingredients_text = ' '.join(row['Cleaned-Ingredients-List'])

        if mood == "Spicy":
            if any(s in ingredients_text for s in ['chili', 'pepper', 'mirch', 'garam masala', 'hot', 'ginger', 'garlic']):
                score += 0.2
            if 'spicy' in recipe_name or 'mirch' in recipe_name or 'achaar' in recipe_name:
                score += 0.1
            if any(c in cuisine for c in ['andhra', 'cheme', 'south indian']):
                score += 0.1
        elif mood == "Comfort":
            if any(s in ingredients_text for s in ['potato', 'rice', 'bread', 'lentil', 'dal', 'butter', 'ghee', 'paneer', 'curd', 'yogurt', 'milk', 'cheese', 'cream']):
                score += 0.2
            if any(c in cuisine for c in ['punjabi', 'north indian', 'gujarati', 'maharashtrian']):
                score += 0.1
            if 'curry' in recipe_name or 'dal' in recipe_name or 'roti' in recipe_name or 'paratha' in recipe_name or 'khichdi' in recipe_name:
                score += 0.1
        elif mood == "Light": # Favor salads, yogurt-based, clear soups, vegetable-heavy
            if any(s in ingredients_text for s in ['yogurt', 'curd', 'cucumber', 'lemon', 'salad', 'cabbage', 'spinach', 'bottle gourd', 'zucchini', 'tomato', 'moong dal', 'poha']):
                score += 0.2
            if any(c in cuisine for c in ['south indian', 'kerala', 'konkan', 'goan', 'odia']):
                score += 0.1
            if 'salad' in recipe_name or 'raita' in recipe_name or 'soup' in recipe_name:
                score += 0.1
        elif mood == "Celebration": # Favor rich, elaborate, special occasion dishes
            if any(s in ingredients_text for s in ['ghee', 'cream', 'nuts', 'saffron', 'paneer', 'lamb', 'chicken', 'mutton', 'biryani', 'korma', 'malai', 'cardamom', 'clove', 'cinnamon', 'pistachio', 'almond', 'cashew']):
                score += 0.3
            if 'biryani' in recipe_name or 'korma' in recipe_name or 'kofta' in recipe_name or 'pulao' in recipe_name or 'tikka' in recipe_name or 'halwa' in recipe_name or 'shahi' in recipe_name:
                score += 0.2
            if any(c in cuisine for c in ['mughlai', 'hyderabadi', 'awadhi']):
                score += 0.1
        elif mood == "Quick Meal":
            if row['Total Time (min)'] <= 45: # Boost recipes truly quick
                score += 0.1
        return min(score, 1.0) # Cap score at 1.0

    filtered_df['mood_score'] = filtered_df.apply(lambda row: get_mood_score(row, selected_mood), axis=1)

    # Combine scores for final ranking
    # Jaccard similarity is weighted higher since it's about actual ingredient match
    filtered_df['final_score'] = (filtered_df['jaccard_similarity'] * 0.7) + \
                                 (filtered_df['mood_score'] * 0.3)

    # Prioritize recipes that use *some* of the user's ingredients if provided
    if user_ingredients_list:
        ranked_recipes = filtered_df[filtered_df['jaccard_similarity'] > 0].sort_values(by='final_score', ascending=False)
        # Fallback: if no recipes match any ingredients, sort by overall score (includes mood/cuisine)
        if ranked_recipes.empty:
            ranked_recipes = filtered_df.sort_values(by='final_score', ascending=False)
            st.info("No recipes found using your exact ingredients. Displaying recommendations based on your mood and cuisine preferences.")
    else: # If user provides no ingredients, sort only by mood/cuisine score
        ranked_recipes = filtered_df.sort_values(by='final_score', ascending=False)

    return ranked_recipes.head(5) # Top 5 recommendations

# --- Streamlit UI Setup ---
st.set_page_config(layout="wide", page_title="Indian Recipe Recommender")

st.title("👨‍🍳 Indian Recipe Recommender")

# Initialize session state variables
if 'run_recommendation' not in st.session_state:
    st.session_state['run_recommendation'] = False
if 'feedback_given' not in st.session_state:
    st.session_state['feedback_given'] = {} # Stores feedback for specific recipes in current session

# Load data at the beginning
df = load_data()

# Get unique cuisines for dropdown, ensure 'Any' is an option and sort
all_cuisines = ['Any'] + sorted(df['Cuisine'].dropna().astype(str).unique().tolist())

# Sidebar for user inputs
st.sidebar.header("Your Preferences")

user_ingredients_input = st.sidebar.text_area(
    "Enter available ingredients (comma-separated):",
    "onion, tomato, potato, cumin, turmeric",
    height=100
)

max_time_options = {
    "Any": 9999,
    "Under 15 mins": 15,
    "Under 30 mins": 30,
    "Under 45 mins": 45,
    "Under 1 hour": 60,
    "Under 1.5 hours": 90,
    "Under 2 hours": 120,
}
selected_time_label = st.sidebar.selectbox("Maximum Total Time:", list(max_time_options.keys()))
max_total_time = max_time_options[selected_time_label]

selected_cuisine = st.sidebar.selectbox("Preferred Cuisine:", all_cuisines)

mood_options = ["Any", "Comfort", "Light", "Spicy", "Celebration", "Quick Meal"]
selected_mood = st.sidebar.selectbox("Current Mood:", mood_options)

if st.sidebar.button("Get Recommendations", key="recommend_button"):
    st.session_state['run_recommendation'] = True
    st.session_state['feedback_given'] = {} # Reset feedback state for new recommendations
    st.rerun()
# --- 4. Output Recommendations ---
if st.session_state['run_recommendation']:
    st.subheader("Your Recommended Recipes:")

    top_recipes = recommend_recipes(df, user_ingredients_input, max_total_time, selected_cuisine, selected_mood)

    if top_recipes.empty:
        st.warning("No recipes found matching your criteria. Try different ingredients or relax your filters.")
    else:
        for idx, recipe in top_recipes.iterrows():
            st.markdown(f"---") # Separator for recipes
            st.header(recipe['Recipe-Name'])

            col1, col2 = st.columns([1, 2]) # Image on left, details on right

            with col1:
                # Display image if URL is valid and exists
                if pd.notna(recipe['Image_URL']) and str(recipe['Image_URL']).strip() and str(recipe['Image_URL']).strip().startswith('http'):
                    st.image(str(recipe['Image_URL']), caption=recipe['Recipe-Name'], use_container_width=True)
                else:
                    st.image("https://via.placeholder.com/200?text=No+Image+Available", caption="No Image Available", use_container_width=True)

            with col2:
                st.subheader("Ingredients:")
                st.write(", ".join(recipe['Cleaned-Ingredients-List']))

                st.subheader("Details:")
                st.write(f"**Total Time:** {recipe['Total Time (min)']} mins")
                st.write(f"**Cuisine:** {recipe['Cuisine']}")
                if user_ingredients_input.strip(): # Only show Jaccard if user provided ingredients
                    st.write(f"**Ingredient Match Score:** {recipe['jaccard_similarity']:.2f}")
                st.write(f"**Mood Score:** {recipe['mood_score']:.2f}")
                st.write(f"**Overall Ranking Score:** {recipe['final_score']:.2f}")

            st.subheader("Instructions:")
            instructions = str(recipe['Instructions']) # Ensure instructions are string type
            # Display truncated instructions with an expander for longer text
            if len(instructions) > 500:
                # Try to find a natural break (end of sentence)
                sentence_end = instructions.find('. ', 400)
                if sentence_end != -1:
                    display_instructions = instructions[:sentence_end + 1] + "..."
                else:
                    display_instructions = instructions[:500] + "..." # Fallback to hard cut
                st.markdown(display_instructions)
                with st.expander("Read More Instructions"):
                    st.markdown(instructions) # Use markdown to preserve formatting
            else:
                st.markdown(instructions) # Use markdown to preserve formatting

            # --- 5. (Bonus) User Feedback ---
            st.markdown("<br>", unsafe_allow_html=True) # Add some space
            st.write(f"Was this recommendation for '{recipe['Recipe-Name']}' helpful?")

            # Create a unique ID for each recipe's feedback buttons
            recipe_feedback_id = f"{recipe['Recipe-Name']}_{recipe['Total Time (min)']}_{idx}"

            if recipe_feedback_id not in st.session_state['feedback_given']:
                col_feedback_good, col_feedback_neutral, col_feedback_bad = st.columns(3)
                with col_feedback_good:
                    if st.button("👍 Good", key=f"good_{recipe_feedback_id}"):
                        st.session_state['feedback_given'][recipe_feedback_id] = 'Good'
                        st.success(f"Thanks for the 'Good' feedback!")
                        st.experimental_rerun()
                with col_feedback_neutral:
                    if st.button("😐 Neutral", key=f"neutral_{recipe_feedback_id}"):
                        st.session_state['feedback_given'][recipe_feedback_id] = 'Neutral'
                        st.info(f"Thanks for the 'Neutral' feedback.")
                        st.experimental_rerun()
                with col_feedback_bad:
                    if st.button("👎 Bad", key=f"bad_{recipe_feedback_id}"):
                        st.session_state['feedback_given'][recipe_feedback_id] = 'Bad'
                        st.warning(f"Thanks for the 'Bad' feedback.")
                        st.experimental_rerun()
            else:
                st.write(f"Feedback given: **{st.session_state['feedback_given'][recipe_feedback_id]}**")

st.markdown("---")
st.markdown("Developed by an AI Assistant. Data from Cleaned Indian Food Dataset.")
