# Resume Screening Using Machine Learning and NLP

## Project Overview

I developed this project to understand how Machine Learning and Natural Language Processing (NLP) can be applied to resume screening. The main idea behind this project is to analyse unstructured resume text, identify patterns and classify resumes based on their existing labels.

Recruiters often receive a large number of applications for a single job opening. Manually reviewing every resume can be time-consuming. Through this project, I wanted to explore how a text classification model could support the initial screening process and reduce repetitive manual work.

This project covers the complete machine learning workflow, starting from data understanding and exploratory data analysis to text preprocessing, feature extraction, model training and performance evaluation.

---

## Business Problem

Resumes contain information about candidates' skills, education, professional experience and qualifications. However, this information is generally available as unstructured text, which makes automated analysis challenging.

The objective is to build a binary classification model that learns patterns from previously labelled resumes and predicts whether a given resume belongs to the `flagged` or `not_flagged` category.

The model is intended as an educational proof of concept for decision support, rather than a replacement for recruiters or a system for automatically accepting or rejecting candidates. The dataset does not establish what the flag represents in a real hiring process.

---

## Project Objectives

- Understand and analyse unstructured resume data.
- Perform exploratory data analysis to identify patterns and class imbalance.
- Clean resume text using Natural Language Processing techniques.
- Convert textual information into numerical features using CountVectorizer.
- Train a supervised machine learning model for binary classification.
- Evaluate model performance using accuracy, precision, recall, F1-score and confusion matrices.
- Understand the limitations of machine learning in recruitment-related applications.

---

## Technologies and Libraries Used

| Technology / Library | Purpose |
|---|---|
| Python | Programming and implementation |
| Jupyter Notebook | Interactive development and experimentation |
| Pandas | Data loading, manipulation and preprocessing |
| NumPy | Numerical computing |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization and confusion matrices |
| NLTK | Stopword handling and NLP resources |
| Gensim | Text tokenization and preprocessing |
| WordCloud | Visualization of frequently occurring words |
| Scikit-learn | Feature extraction, model training and evaluation |

---

## Dataset Description

The project uses a CSV dataset containing 125 labelled resumes. Each record contains resume text and a corresponding classification label.

### Dataset Attributes

| Column | Description |
|---|---|
| `resume_id` | Unique identifier for each resume |
| `resume_text` | Unstructured textual content of the resume |
| `class` | Classification label: flagged or not_flagged |

I considered `resume_text` as the input feature and `class` as the target variable. The resume identifier was excluded from the model because it does not provide meaningful information for text classification.

### Class Distribution

| Class | Numerical Label | Number of Resumes | Percentage |
|---|---:|---:|---:|
| Not Flagged | 0 | 92 | 73.6% |
| Flagged | 1 | 33 | 26.4% |
| Total | - | 125 | 100% |

The dataset is imbalanced, with a larger number of not-flagged resumes. This is important when evaluating the model because accuracy alone may not adequately represent its ability to identify the minority class.

---

## Project Workflow

```mermaid
flowchart TD
    A[Resume Dataset] --> B[Data Understanding]
    B --> C[Exploratory Data Analysis]
    C --> D[Text Cleaning and NLP Preprocessing]
    D --> E[Feature Extraction using CountVectorizer]
    E --> F[Train-Test Split]
    F --> G[Multinomial Naive Bayes]
    G --> H[Model Predictions]
    H --> I[Model Evaluation]
    I --> J[Resume Classification]
```

---

## Implementation and Methodology

### 1. Data Loading and Understanding

I started by loading the resume dataset using Pandas with Latin-1 encoding. Before training the model, I inspected the dataset structure, data types, missing values and distribution of the target variable.

The dataset contained 125 records with no missing values in the resume text and classification columns.

I retained only the columns required for classification and converted the categorical target labels into numerical values:

- `flagged` = 1
- `not_flagged` = 0

This made the target variable suitable for supervised machine learning.

### 2. Exploratory Data Analysis (EDA)

Before building the model, I performed exploratory data analysis to understand the characteristics of the dataset.

The main activities performed during this stage were:

- Understanding the structure and dimensions of the dataset.
- Checking for missing values.
- Analysing the distribution of target classes.
- Identifying class imbalance.
- Examining the textual content of resumes.
- Visualizing frequently occurring words using word clouds.

I used Seaborn to visualize the distribution of the target classes. The visualization helped me identify the imbalance between flagged and not-flagged resumes.

I also generated separate word clouds for both categories to explore frequently occurring words and understand differences in vocabulary.

Word clouds provide an exploratory view of word frequency, but they do not necessarily establish which words are reliable predictors of a class.

### 3. Text Cleaning and NLP Preprocessing

Resume text is unstructured and contains words and formatting elements that may not be useful for classification.

I applied Natural Language Processing techniques to reduce unnecessary information before feature extraction.

The preprocessing involved:

- Removing carriage return characters from resume text.
- Converting text into lowercase tokens using Gensim's `simple_preprocess` function.
- Filtering common English stopwords using NLTK and Gensim.
- Removing additional words such as `email`, `com`, `edu` and `subject`.
- Filtering tokens with two or fewer characters.
- Combining the remaining tokens into cleaned text.

#### Example of Text Preprocessing

**Original Text:**

Experienced Python Developer with SQL and Data Analysis skills.

**Processed Text:**

experienced python developer sql data analysis skills

This step produces a cleaned text column that can be used for numerical feature extraction.

One limitation I identified in this approach is that removing short tokens can also discard meaningful technical terms such as R, C and ML.

### 4. Feature Extraction Using CountVectorizer

Machine learning algorithms cannot directly process raw textual information. Therefore, I used CountVectorizer from the Scikit-learn library to convert the cleaned resume text into numerical features.

CountVectorizer creates a vocabulary of unique words and represents each resume using the frequency of those words.

This technique is commonly known as the Bag-of-Words model.

#### Example of Bag-of-Words Representation

| Resume | Python | SQL | Analysis |
|---|---:|---:|---:|
| Resume A | 2 | 1 | 1 |
| Resume B | 0 | 2 | 1 |
| Resume C | 1 | 0 | 2 |

Each row represents a resume, while each column represents a word in the vocabulary.

The resulting sparse numerical matrix is used as input to the machine learning model.

#### Advantages of CountVectorizer

- Simple to understand and implement.
- Computationally efficient.
- Suitable for traditional text classification algorithms.
- Compatible with Multinomial Naive Bayes.
- Provides a numerical representation of word frequencies.

One limitation of this approach is that it captures word frequencies rather than semantic meaning or word order.

### 5. Training and Testing Data

I divided the dataset into training and testing sets using an 80:20 ratio.

| Dataset | Percentage | Number of Records |
|---|---:|---:|
| Training Dataset | 80% | 100 |
| Testing Dataset | 20% | 25 |

The training dataset is used to learn classification patterns from previously labelled resumes.

The testing dataset is used to evaluate the performance of the trained model on held-out records.

In the reference workflow, CountVectorizer is fitted before the train-test split. A better approach would be to split the raw text first and fit the vectorizer only on the training dataset to prevent information from the test set influencing the vocabulary.

Using a fixed random seed and stratified splitting would also improve reproducibility and class representation.

### 6. Model Selection and Training

For this project, I used the **Multinomial Naive Bayes** algorithm.

Multinomial Naive Bayes is a probabilistic supervised machine learning algorithm commonly used for text classification problems such as:

- Spam detection.
- Sentiment analysis.
- Document classification.
- News categorization.
- Resume text classification.

The algorithm uses Bayes' theorem to estimate the probability of a document belonging to a particular class based on its textual features.

It assumes that features are conditionally independent given the target class.

#### Why I Selected Multinomial Naive Bayes

- It works well with word-count-based features.
- It handles sparse feature matrices efficiently.
- It requires relatively low computational resources.
- It is straightforward to implement and interpret.
- It provides a useful baseline for text classification problems.

#### Model Configuration

The reference implementation uses the following configuration:

```python
from sklearn.naive_bayes import MultinomialNB

model = MultinomialNB(alpha=3)

model.fit(X_train, y_train)
```

The `alpha` parameter represents additive smoothing, which helps prevent zero probabilities for words that are not present in a particular class during training.

---

## Model Evaluation

After training the model, I evaluated its performance using multiple classification metrics instead of relying only on accuracy.

This is particularly important because the dataset contains an imbalance between the two target classes.

### Evaluation Metrics

| Metric | Description |
|---|---|
| Accuracy | Percentage of correctly classified resumes |
| Precision | Proportion of predicted flagged resumes that are actually flagged |
| Recall | Proportion of actual flagged resumes correctly identified by the model |
| F1-Score | Harmonic mean of precision and recall |
| Confusion Matrix | Distribution of correct and incorrect predictions |

### Reference Model Performance

The following results are from the reference notebook and provide a baseline for comparison. Results from my own implementation should be reported after running and verifying the notebook.

| Evaluation Metric | Result |
|---|---:|
| Training Accuracy | 93% |
| Testing Accuracy | 88% |
| Precision - Flagged Class | 100% |
| Recall - Flagged Class | 25% |
| F1-Score - Flagged Class | 40% |

### Classification Report

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Not Flagged (0) | 0.88 | 1.00 | 0.93 | 21 |
| Flagged (1) | 1.00 | 0.25 | 0.40 | 4 |
| Macro Average | 0.94 | 0.62 | 0.67 | 25 |
| Weighted Average | 0.90 | 0.88 | 0.85 | 25 |

### Confusion Matrix

| Actual / Predicted | Not Flagged | Flagged |
|---|---:|---:|
| Not Flagged | 21 | 0 |
| Flagged | 3 | 1 |

### Interpretation of Results

Although the reference model achieved a testing accuracy of 88%, it identified only one out of four flagged resumes in the testing dataset.

An always-not-flagged classifier would already achieve 84% accuracy on this particular test set.

This indicates that accuracy alone is not sufficient to determine whether a classification model is effective.

The model demonstrates strong precision for the flagged category in this test set, but its low recall indicates that there is considerable scope for improvement in identifying minority-class records.

One of the important observations from this project is that selecting appropriate evaluation metrics is just as important as selecting the machine learning algorithm.

---

## Business Applications

This project helped me understand how Machine Learning and Natural Language Processing could potentially be applied to recruitment analytics.

Some potential applications of similar systems include:

- Organizing and categorizing large volumes of resumes.
- Supporting initial resume review.
- Reducing repetitive manual text-processing tasks.
- Assisting HR teams with recruitment analytics.
- Identifying records that require further human assessment.
- Supporting data-driven recruitment workflows.

However, these potential benefits have not been measured in this project.

The current model is an educational prototype and should not be used for making actual hiring decisions without further validation, fairness assessments and appropriate human oversight.

---

## Repository Structure

```text
Resume-Screening-ML/
|
|-- data/
|   |-- resume_data.csv
|
|-- 004_Resume_Selection.ipynb
|
|-- README.md
```

The dataset should only be included in a public repository if its redistribution is permitted and personal information has been appropriately removed.

---

## Installation and Execution

### Prerequisites

Make sure the following software is installed on your system:

- Python 3
- pip
- Jupyter Notebook
- Git (optional)

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/Resume-Screening-ML.git
```

### Step 2: Navigate to the Project Directory

```bash
cd Resume-Screening-ML
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the virtual environment on Windows:

```cmd
.venv\Scripts\activate
```

### Step 4: Install Required Libraries

```bash
pip install pandas numpy matplotlib seaborn nltk gensim wordcloud scikit-learn notebook
```

### Step 5: Download NLTK Resources

```bash
python -m nltk.downloader punkt stopwords
```

### Step 6: Launch Jupyter Notebook

```bash
jupyter notebook
```

Open the `004_Resume_Selection.ipynb` notebook and execute all the cells sequentially.

Ensure that the dataset is available at:

```text
data/resume_data.csv
```

### Compatibility Note

The original reference notebook uses some older library APIs. When using newer versions of Scikit-learn and Seaborn, certain functions may require minor modifications.

For example:

```python
get_feature_names()
```

May need to be replaced with:

```python
get_feature_names_out()
```

Similarly, Seaborn count plots may require the explicit `x=` argument.

The installation instructions are a suggested setup rather than a tested, version-pinned environment.

---

## Challenges and Limitations

While working on this project, I identified several limitations that could affect the overall performance of the classification model.

- The dataset contains only 125 resumes.
- Class imbalance affects the identification of flagged resumes.
- Bag-of-Words does not capture contextual or semantic relationships between words.
- Text preprocessing may remove meaningful technical abbreviations.
- The reference train-test split does not use stratification or a fixed random seed.
- Fitting CountVectorizer before splitting the dataset introduces a potential data leakage issue.
- The model does not compare candidate resumes against specific job descriptions.
- The dataset labels do not establish candidate suitability or hiring eligibility.
- Resume data can contain personal information and historical biases that require careful handling.

Understanding these limitations helped me recognize the importance of data quality, reproducibility and appropriate model evaluation.

---

## Future Enhancements

I would like to extend this project by implementing the following improvements:

- Use a larger and more representative resume dataset.
- Implement TF-IDF for improved feature representation.
- Compare Multinomial Naive Bayes with Logistic Regression and Support Vector Machines.
- Implement stratified cross-validation.
- Explore techniques for handling class imbalance.
- Perform hyperparameter tuning to improve recall and F1-score.
- Create a Scikit-learn Pipeline to combine feature extraction and classification.
- Explore semantic embeddings to capture contextual information from resumes.
- Explore resume and job description matching as a separate task.
- Develop a simple interactive user interface using Streamlit.
- Demonstrate PDF and DOCX resume text extraction using anonymized or synthetic resumes.
- Evaluate model fairness and data privacy before considering real-world deployment.

These enhancements represent future development opportunities and are not part of the current implementation.

---

## Key Learnings

Working on this project helped me gain practical experience in combining Data Analytics, Natural Language Processing and Machine Learning within a single workflow.

Some of the major concepts I learned through this project include:

- Handling and analysing unstructured textual data.
- Performing exploratory data analysis using Python.
- Understanding class imbalance in classification problems.
- Applying Natural Language Processing techniques.
- Converting textual data into numerical feature representations.
- Understanding the working principles of Multinomial Naive Bayes.
- Training and evaluating supervised machine learning models.
- Interpreting classification reports and confusion matrices.
- Understanding the limitations of traditional text classification approaches.
- Connecting technical solutions with business problems.

One of my biggest takeaways from this project is that achieving high accuracy does not necessarily mean that a model is reliable.

Understanding the dataset, choosing appropriate evaluation metrics and analysing incorrect predictions are equally important when developing machine learning solutions.

---

## Conclusion

This project provided me with practical exposure to the end-to-end process of developing a machine learning solution for unstructured textual data.

By combining exploratory data analysis, Natural Language Processing, feature engineering and supervised machine learning, I was able to explore how resume classification can support recruitment-related analytics.

The project also helped me understand the importance of evaluating machine learning models from both technical and business perspectives.

Moving forward, I would like to explore more advanced NLP techniques, semantic embeddings and machine learning algorithms to improve the performance and capabilities of similar text classification systems.

---

## Author

**Mohammad Aswaan Hussain**

Computer Science Engineering Graduate | 2026

CMR Technical Campus

Interested in Business Analytics, Data Science, Machine Learning and AI Engineering.

**Email:** [aswaangjl@gmail.com](mailto:aswaangjl@gmail.com)

---

If you find this project interesting or have suggestions for improvement, feel free to connect with me or explore my other repositories.
