"""
Telco Customer Churn Analytics Dashboard
Interactive Streamlit App for Churn Analysis & Prediction
"""
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Telco Churn Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        font-weight: bold;
        color: #2c3e50;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 10px;
        padding: 20px;
        color: white;
        text-align: center;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: bold;
    }
    .metric-label {
        font-size: 1rem;
        opacity: 0.9;
    }
    .insight-box {
        background-color: #f8f9fa;
        border-left: 4px solid #28a745;
        padding: 15px;
        margin: 10px 0;
        border-radius: 5px;
    }
    .risk-high { color: #e74c3c; font-weight: bold; }
    .risk-medium { color: #f39c12; font-weight: bold; }
    .risk-low { color: #2ecc71; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

# Load data
@st.cache_data
def load_data():
    df = pd.read_excel('data/raw/Telco_customer_churn.xlsx')
    # Clean data
    df['Total Charges'] = pd.to_numeric(df['Total Charges'], errors='coerce')
    df.loc[df['Total Charges'].isna(), 'Total Charges'] = df.loc[df['Total Charges'].isna(), 'Monthly Charges']
    df['Tenure Group'] = pd.cut(df['Tenure Months'], 
                                 bins=[0, 12, 24, 36, 48, 60, 100],
                                 labels=['0-12', '13-24', '25-36', '37-48', '49-60', '60+'])
    df['Monthly Charge Group'] = pd.cut(df['Monthly Charges'],
                                         bins=[0, 35, 50, 70, 90, 120],
                                         labels=['<$35', '$35-50', '$50-70', '$70-90', '$90+'])
    # Risk score
    risk_score = 0
    risk_score += (df['Contract'] == 'Month-to-month').astype(int) * 3
    risk_score += (df['Tenure Months'] < 12).astype(int) * 2
    risk_score += (df['Payment Method'] == 'Electronic check').astype(int) * 2
    risk_score += (df['Internet Service'] == 'Fiber optic').astype(int) * 1
    risk_score += (df['Online Security'] == 'No').astype(int) * 1
    risk_score += (df['Tech Support'] == 'No').astype(int) * 1
    risk_score += (df['Senior Citizen'] == 'Yes').astype(int) * 1
    risk_score += (df['Partner'] == 'No').astype(int) * 1
    df['risk_score'] = risk_score

    # Segment
    def segment(row):
        if row['Tenure Months'] < 12 and row['Contract'] == 'Month-to-month':
            return 'High-Risk New'
        elif row['Tenure Months'] > 36:
            return 'Loyal Long-Term'
        elif row['Monthly Charges'] > 80 and row['Contract'] == 'Month-to-month':
            return 'High-Value At-Risk'
        elif row['Monthly Charges'] < 50 and row['Payment Method'] == 'Electronic check':
            return 'Price-Sensitive'
        else:
            return 'Standard'
    df['segment'] = df.apply(segment, axis=1)

    return df

# Load data
try:
    df = load_data()
except:
    # Fallback for demo
    df = pd.DataFrame()

# Sidebar
st.sidebar.title("🔧 Dashboard Controls")

page = st.sidebar.radio("Select Page:", [
    "📈 Executive Overview",
    "🔍 Churn Analysis",
    "👥 Customer Segments",
    "⚠️ Risk Scoring",
    "🤖 Churn Prediction",
    "📋 Data Explorer"
])

# Filters
st.sidebar.markdown("---")
st.sidebar.subheader("🎛️ Filters")

if not df.empty:
    contract_filter = st.sidebar.multiselect(
        "Contract Type", 
        options=df['Contract'].unique(),
        default=df['Contract'].unique()
    )

    payment_filter = st.sidebar.multiselect(
        "Payment Method",
        options=df['Payment Method'].unique(),
        default=df['Payment Method'].unique()
    )

    tenure_filter = st.sidebar.slider(
        "Tenure (Months)",
        min_value=int(df['Tenure Months'].min()),
        max_value=int(df['Tenure Months'].max()),
        value=(0, 72)
    )

    # Apply filters
    df_filtered = df[
        (df['Contract'].isin(contract_filter)) &
        (df['Payment Method'].isin(payment_filter)) &
        (df['Tenure Months'] >= tenure_filter[0]) &
        (df['Tenure Months'] <= tenure_filter[1])
    ]
else:
    df_filtered = df

# ===================== PAGE 1: EXECUTIVE OVERVIEW =====================
if page == "📈 Executive Overview":
    st.markdown('<div class="main-header">📊 Telco Customer Churn Analytics</div>', unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: #666;'>Real-time insights into customer retention and churn risk</p>", unsafe_allow_html=True)

    if not df_filtered.empty:
        # KPI Cards
        col1, col2, col3, col4 = st.columns(4)

        total_customers = len(df_filtered)
        churned = df_filtered['Churn Value'].sum()
        churn_rate = (churned / total_customers) * 100
        avg_monthly = df_filtered['Monthly Charges'].mean()
        total_revenue = df_filtered['Monthly Charges'].sum()
        at_risk_revenue = df_filtered[df_filtered['Churn Value'] == 1]['Monthly Charges'].sum()
        avg_cltv = df_filtered['CLTV'].mean()

        with col1:
            st.metric("Total Customers", f"{total_customers:,}", delta=None)
        with col2:
            st.metric("Churn Rate", f"{churn_rate:.1f}%", 
                     delta=f"{churned:,} churned", delta_color="inverse")
        with col3:
            st.metric("Revenue at Risk", f"${at_risk_revenue:,.0f}/mo", 
                     delta=f"{(at_risk_revenue/total_revenue)*100:.1f}% of total", delta_color="inverse")
        with col4:
            st.metric("Avg CLTV", f"${avg_cltv:,.0f}", delta=None)

        st.markdown("---")

        # Charts Row 1
        col1, col2 = st.columns(2)

        with col1:
            st.markdown('<div class="sub-header">Churn Distribution</div>', unsafe_allow_html=True)
            labels = ['Retained', 'Churned']
            values = [total_customers - churned, churned]
            colors = ['#2ecc71', '#e74c3c']
            fig = go.Figure(data=[go.Pie(labels=labels, values=values, hole=0.4,
                                          marker_colors=colors, textinfo='label+percent')])
            fig.update_layout(showlegend=False, height=350)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.markdown('<div class="sub-header">Churn by Contract Type</div>', unsafe_allow_html=True)
            contract_data = df_filtered.groupby('Contract')['Churn Value'].mean() * 100
            fig = go.Figure(data=[go.Bar(
                x=contract_data.index, y=contract_data.values,
                marker_color=['#e74c3c', '#f39c12', '#2ecc71']
            )])
            fig.update_layout(height=350, yaxis_title='Churn Rate (%)')
            st.plotly_chart(fig, use_container_width=True)

        # Charts Row 2
        col1, col2 = st.columns(2)

        with col1:
            st.markdown('<div class="sub-header">Churn by Tenure</div>', unsafe_allow_html=True)
            tenure_data = df_filtered.groupby('Tenure Group')['Churn Value'].mean() * 100
            fig = go.Figure(data=[go.Bar(
                x=tenure_data.index, y=tenure_data.values,
                marker_color=['#e74c3c', '#e67e22', '#f1c40f', '#2ecc71', '#27ae60', '#16a085']
            )])
            fig.update_layout(height=350, yaxis_title='Churn Rate (%)')
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.markdown('<div class="sub-header">Revenue Impact by Segment</div>', unsafe_allow_html=True)
            segment_data = df_filtered.groupby('segment').agg({
                'Churn Value': 'sum',
                'Monthly Charges': 'sum'
            }).reset_index()
            segment_data['revenue_lost'] = segment_data['Monthly Charges'] * (segment_data['Churn Value'] / 
                                                                              df_filtered.groupby('segment')['Churn Value'].count().values)
            fig = px.bar(segment_data, x='segment', y='revenue_lost', 
                        color='segment', height=350)
            st.plotly_chart(fig, use_container_width=True)

        # Key Insights
        st.markdown('<div class="sub-header">💡 Key Insights</div>', unsafe_allow_html=True)

        insights = []
        if churn_rate > 25:
            insights.append(f"🚨 <span class='risk-high'>CRITICAL:</span> Churn rate is {churn_rate:.1f}% - above industry benchmark of 15%")

        mtm_rate = df_filtered[df_filtered['Contract'] == 'Month-to-month']['Churn Value'].mean() * 100
        if mtm_rate > 40:
            insights.append(f"⚠️ <span class='risk-high'>HIGH RISK:</span> Month-to-month customers have {mtm_rate:.1f}% churn rate")

        new_cust_rate = df_filtered[df_filtered['Tenure Months'] < 12]['Churn Value'].mean() * 100
        if new_cust_rate > 40:
            insights.append(f"⚠️ <span class='risk-high'>ONBOARDING ISSUE:</span> New customers (0-12 mo) churn at {new_cust_rate:.1f}%")

        ec_rate = df_filtered[df_filtered['Payment Method'] == 'Electronic check']['Churn Value'].mean() * 100
        if ec_rate > 40:
            insights.append(f"💳 <span class='risk-medium'>PAYMENT FRICTION:</span> Electronic check users churn at {ec_rate:.1f}%")

        for insight in insights:
            st.markdown(f'<div class="insight-box">{insight}</div>', unsafe_allow_html=True)
    else:
        st.warning("No data available. Please check data source.")


# ===================== PAGE 2: CHURN ANALYSIS =====================
elif page == "🔍 Churn Analysis":
    st.markdown('<div class="main-header">🔍 Deep Dive Churn Analysis</div>', unsafe_allow_html=True)

    if not df_filtered.empty:
        tab1, tab2, tab3, tab4 = st.tabs(["Demographics", "Services", "Contract & Payment", "Geographic"])

        with tab1:
            st.subheader("Churn by Demographics")
            col1, col2 = st.columns(2)

            with col1:
                # Gender
                gender_data = df_filtered.groupby('Gender')['Churn Value'].mean() * 100
                fig = px.bar(x=gender_data.index, y=gender_data.values, 
                            color=gender_data.values, color_continuous_scale='RdYlGn_r',
                            labels={'x': 'Gender', 'y': 'Churn Rate (%)'})
                fig.update_layout(height=350)
                st.plotly_chart(fig, use_container_width=True)

            with col2:
                # Senior Citizen
                senior_data = df_filtered.groupby('Senior Citizen')['Churn Value'].mean() * 100
                fig = px.bar(x=senior_data.index, y=senior_data.values,
                            color=senior_data.values, color_continuous_scale='RdYlGn_r',
                            labels={'x': 'Senior Citizen', 'y': 'Churn Rate (%)'})
                fig.update_layout(height=350)
                st.plotly_chart(fig, use_container_width=True)

            col1, col2 = st.columns(2)
            with col1:
                # Partner
                partner_data = df_filtered.groupby('Partner')['Churn Value'].mean() * 100
                fig = px.bar(x=partner_data.index, y=partner_data.values,
                            color=partner_data.values, color_continuous_scale='RdYlGn_r',
                            labels={'x': 'Partner', 'y': 'Churn Rate (%)'})
                fig.update_layout(height=350)
                st.plotly_chart(fig, use_container_width=True)

            with col2:
                # Dependents
                dep_data = df_filtered.groupby('Dependents')['Churn Value'].mean() * 100
                fig = px.bar(x=dep_data.index, y=dep_data.values,
                            color=dep_data.values, color_continuous_scale='RdYlGn_r',
                            labels={'x': 'Dependents', 'y': 'Churn Rate (%)'})
                fig.update_layout(height=350)
                st.plotly_chart(fig, use_container_width=True)

        with tab2:
            st.subheader("Churn by Services")
            service_cols = ['Phone Service', 'Multiple Lines', 'Internet Service',
                           'Online Security', 'Online Backup', 'Device Protection',
                           'Tech Support', 'Streaming TV', 'Streaming Movies']

            for i in range(0, len(service_cols), 3):
                cols = st.columns(3)
                for j, col in enumerate(service_cols[i:i+3]):
                    with cols[j]:
                        svc_data = df_filtered.groupby(col)['Churn Value'].mean() * 100
                        fig = px.bar(x=svc_data.index, y=svc_data.values,
                                    color=svc_data.values, color_continuous_scale='RdYlGn_r',
                                    title=col, labels={'y': 'Churn Rate (%)'})
                        fig.update_layout(height=280, showlegend=False)
                        st.plotly_chart(fig, use_container_width=True)

        with tab3:
            st.subheader("Contract & Payment Analysis")
            col1, col2 = st.columns(2)

            with col1:
                # Contract type
                contract_data = df_filtered.groupby('Contract')['Churn Value'].mean() * 100
                fig = px.bar(x=contract_data.index, y=contract_data.values,
                            color=contract_data.values, color_continuous_scale='RdYlGn_r',
                            labels={'x': 'Contract', 'y': 'Churn Rate (%)'})
                fig.update_layout(height=350)
                st.plotly_chart(fig, use_container_width=True)

            with col2:
                # Payment method
                payment_data = df_filtered.groupby('Payment Method')['Churn Value'].mean() * 100
                fig = px.bar(x=payment_data.index, y=payment_data.values,
                            color=payment_data.values, color_continuous_scale='RdYlGn_r',
                            labels={'x': 'Payment Method', 'y': 'Churn Rate (%)'})
                fig.update_layout(height=350, xaxis_tickangle=-45)
                st.plotly_chart(fig, use_container_width=True)

            # Monthly charges distribution
            st.subheader("Monthly Charges Distribution")
            fig = px.histogram(df_filtered, x='Monthly Charges', color='Churn Value',
                              nbins=50, barmode='overlay', opacity=0.7,
                              labels={'Churn Value': 'Churned'})
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

        with tab4:
            st.subheader("Geographic Distribution")
            # City-level churn
            city_data = df_filtered.groupby('City')['Churn Value'].agg(['count', 'mean']).reset_index()
            city_data = city_data[city_data['count'] >= 10]  # Filter small cities
            city_data['churn_rate'] = city_data['mean'] * 100
            city_data = city_data.sort_values('churn_rate', ascending=False).head(20)

            fig = px.bar(city_data, x='City', y='churn_rate', color='churn_rate',
                        color_continuous_scale='RdYlGn_r',
                        labels={'churn_rate': 'Churn Rate (%)'})
            fig.update_layout(height=500, xaxis_tickangle=-45)
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("No data available.")


# ===================== PAGE 3: CUSTOMER SEGMENTS =====================
elif page == "👥 Customer Segments":
    st.markdown('<div class="main-header">👥 Customer Segmentation</div>', unsafe_allow_html=True)

    if not df_filtered.empty:
        # Segment overview
        segment_summary = df_filtered.groupby('segment').agg({
            'CustomerID': 'count',
            'Churn Value': ['sum', 'mean'],
            'Monthly Charges': 'mean',
            'Tenure Months': 'mean',
            'CLTV': 'mean',
            'risk_score': 'mean'
        }).round(2)
        segment_summary.columns = ['Count', 'Churned', 'Churn_Rate', 'Avg_Monthly', 
                                    'Avg_Tenure', 'Avg_CLTV', 'Avg_Risk']
        segment_summary['Churn_Rate'] = segment_summary['Churn_Rate'] * 100
        segment_summary = segment_summary.reset_index()

        st.subheader("Segment Summary Table")
        st.dataframe(segment_summary, use_container_width=True)

        # Segment visualization
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Segment Size Distribution")
            fig = px.pie(segment_summary, values='Count', names='segment', hole=0.4)
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.subheader("Churn Rate by Segment")
            fig = px.bar(segment_summary, x='segment', y='Churn_Rate',
                        color='Churn_Rate', color_continuous_scale='RdYlGn_r')
            fig.update_layout(height=400, yaxis_title='Churn Rate (%)')
            st.plotly_chart(fig, use_container_width=True)

        # Segment comparison
        st.subheader("Segment Comparison Radar Chart")

        # Normalize metrics for radar
        radar_data = segment_summary[['segment', 'Churn_Rate', 'Avg_Monthly', 
                                       'Avg_Tenure', 'Avg_CLTV', 'Avg_Risk']].copy()
        for col in ['Churn_Rate', 'Avg_Monthly', 'Avg_Tenure', 'Avg_CLTV', 'Avg_Risk']:
            radar_data[col] = (radar_data[col] - radar_data[col].min()) / (radar_data[col].max() - radar_data[col].min())

        categories = ['Churn_Rate', 'Avg_Monthly', 'Avg_Tenure', 'Avg_CLTV', 'Avg_Risk']
        fig = go.Figure()
        for _, row in radar_data.iterrows():
            fig.add_trace(go.Scatterpolar(
                r=row[categories].values.tolist() + [row[categories].values[0]],
                theta=categories + [categories[0]],
                fill='toself',
                name=row['segment']
            ))
        fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                         showlegend=True, height=500)
        st.plotly_chart(fig, use_container_width=True)

        # Segment recommendations
        st.subheader("🎯 Segment-Specific Strategies")

        strategies = {
            'High-Risk New': [
                "🎁 Offer 3-month discount for switching to annual contract",
                "📞 Assign dedicated onboarding specialist",
                "📚 Provide product training webinars",
                "⏰ Proactive check-in at 30, 60, 90 days"
            ],
            'Loyal Long-Term': [
                "🏆 VIP loyalty rewards program",
                "💎 Exclusive service upgrades",
                "📱 Priority customer support",
                "🎂 Anniversary discounts"
            ],
            'High-Value At-Risk': [
                "💰 Price match guarantee",
                "🤝 Executive relationship manager",
                "📊 Quarterly business reviews",
                "🎁 Service bundle discounts"
            ],
            'Price-Sensitive': [
                "💵 Budget-friendly plan options",
                "📉 Annual payment discount (15% off)",
                "🔄 Referral bonus program",
                "📦 Basic service bundle"
            ],
            'Standard': [
                "📋 Regular satisfaction surveys",
                "🎯 Targeted upsell campaigns",
                "📚 Self-service portal improvements",
                "💬 Community engagement"
            ]
        }

        for segment, actions in strategies.items():
            with st.expander(f"📌 {segment} Segment"):
                for action in actions:
                    st.markdown(f"- {action}")
    else:
        st.warning("No data available.")


# ===================== PAGE 4: RISK SCORING =====================
elif page == "⚠️ Risk Scoring":
    st.markdown('<div class="main-header">⚠️ Customer Risk Scoring</div>', unsafe_allow_html=True)

    if not df_filtered.empty:
        # Risk distribution
        st.subheader("Risk Score Distribution")
        fig = px.histogram(df_filtered, x='risk_score', color='Churn Value',
                          nbins=20, barmode='overlay', opacity=0.7,
                          labels={'Churn Value': 'Churned'})
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

        # Risk categories
        df_filtered['risk_category'] = pd.cut(df_filtered['risk_score'],
                                               bins=[0, 3, 6, 10],
                                               labels=['Low (0-3)', 'Medium (4-6)', 'High (7-10)'])

        col1, col2, col3 = st.columns(3)

        risk_summary = df_filtered.groupby('risk_category').agg({
            'CustomerID': 'count',
            'Churn Value': 'mean',
            'Monthly Charges': 'sum'
        }).reset_index()
        risk_summary['churn_rate'] = risk_summary['Churn Value'] * 100

        with col1:
            low_risk = risk_summary[risk_summary['risk_category'] == 'Low (0-3)']
            if not low_risk.empty:
                st.metric("Low Risk Customers", f"{low_risk['CustomerID'].values[0]:,}")
                st.metric("Churn Rate", f"{low_risk['churn_rate'].values[0]:.1f}%")

        with col2:
            med_risk = risk_summary[risk_summary['risk_category'] == 'Medium (4-6)']
            if not med_risk.empty:
                st.metric("Medium Risk Customers", f"{med_risk['CustomerID'].values[0]:,}")
                st.metric("Churn Rate", f"{med_risk['churn_rate'].values[0]:.1f}%")

        with col3:
            high_risk = risk_summary[risk_summary['risk_category'] == 'High (7-10)']
            if not high_risk.empty:
                st.metric("High Risk Customers", f"{high_risk['CustomerID'].values[0]:,}", delta_color="inverse")
                st.metric("Churn Rate", f"{high_risk['churn_rate'].values[0]:.1f}%", delta_color="inverse")

        # High risk customer table
        st.subheader("🚨 Top 20 Highest Risk Customers")
        high_risk_customers = df_filtered.nlargest(20, 'risk_score')[
            ['CustomerID', 'Tenure Months', 'Contract', 'Payment Method', 
             'Monthly Charges', 'Churn Value', 'risk_score', 'segment']
        ]
        st.dataframe(high_risk_customers, use_container_width=True)

        # Risk factors breakdown
        st.subheader("Risk Factor Analysis")
        risk_factors = {
            'Month-to-month Contract': (df_filtered['Contract'] == 'Month-to-month').sum(),
            'New Customer (<12 mo)': (df_filtered['Tenure Months'] < 12).sum(),
            'Electronic Check': (df_filtered['Payment Method'] == 'Electronic check').sum(),
            'Fiber Optic': (df_filtered['Internet Service'] == 'Fiber optic').sum(),
            'No Online Security': (df_filtered['Online Security'] == 'No').sum(),
            'No Tech Support': (df_filtered['Tech Support'] == 'No').sum(),
            'Senior Citizen': (df_filtered['Senior Citizen'] == 'Yes').sum(),
            'No Partner': (df_filtered['Partner'] == 'No').sum()
        }

        risk_df = pd.DataFrame(list(risk_factors.items()), columns=['Risk Factor', 'Count'])
        risk_df['Percentage'] = (risk_df['Count'] / len(df_filtered)) * 100

        fig = px.bar(risk_df, x='Risk Factor', y='Percentage', color='Percentage',
                    color_continuous_scale='RdYlGn_r')
        fig.update_layout(height=400, xaxis_tickangle=-45)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("No data available.")


# ===================== PAGE 5: CHURN PREDICTION =====================
elif page == "🤖 Churn Prediction":
    st.markdown('<div class="main-header">🤖 Churn Prediction Simulator</div>', unsafe_allow_html=True)

    st.info("Enter customer details to predict churn probability and get retention recommendations.")

    col1, col2, col3 = st.columns(3)

    with col1:
        gender = st.selectbox("Gender", ['Male', 'Female'])
        senior = st.selectbox("Senior Citizen", ['No', 'Yes'])
        partner = st.selectbox("Partner", ['No', 'Yes'])
        dependents = st.selectbox("Dependents", ['No', 'Yes'])
        tenure = st.slider("Tenure (Months)", 0, 72, 12)

    with col2:
        phone_service = st.selectbox("Phone Service", ['No', 'Yes'])
        multiple_lines = st.selectbox("Multiple Lines", ['No', 'No phone service', 'Yes'])
        internet_service = st.selectbox("Internet Service", ['DSL', 'Fiber optic', 'No'])
        online_security = st.selectbox("Online Security", ['No', 'No internet service', 'Yes'])
        online_backup = st.selectbox("Online Backup", ['No', 'No internet service', 'Yes'])

    with col3:
        device_protection = st.selectbox("Device Protection", ['No', 'No internet service', 'Yes'])
        tech_support = st.selectbox("Tech Support", ['No', 'No internet service', 'Yes'])
        streaming_tv = st.selectbox("Streaming TV", ['No', 'No internet service', 'Yes'])
        streaming_movies = st.selectbox("Streaming Movies", ['No', 'No internet service', 'Yes'])
        contract = st.selectbox("Contract", ['Month-to-month', 'One year', 'Two year'])

    col1, col2 = st.columns(2)
    with col1:
        paperless = st.selectbox("Paperless Billing", ['No', 'Yes'])
    with col2:
        payment = st.selectbox("Payment Method", 
                              ['Electronic check', 'Mailed check', 
                               'Bank transfer (automatic)', 'Credit card (automatic)'])

    monthly_charges = st.slider("Monthly Charges ($)", 0, 120, 70)

    if st.button("🔮 Predict Churn Risk", type="primary"):
        # Calculate risk score (simplified rule-based for demo)
        risk = 0
        if contract == 'Month-to-month': risk += 3
        if tenure < 12: risk += 2
        if payment == 'Electronic check': risk += 2
        if internet_service == 'Fiber optic': risk += 1
        if online_security == 'No': risk += 1
        if tech_support == 'No': risk += 1
        if senior == 'Yes': risk += 1
        if partner == 'No': risk += 1

        max_risk = 12
        churn_prob = min(risk / max_risk * 100, 100)

        # Display result
        st.markdown("---")

        if churn_prob >= 70:
            risk_level = "🔴 HIGH RISK"
            risk_color = "#e74c3c"
            action = "🚨 IMMEDIATE ACTION REQUIRED: Offer 25% discount + dedicated support"
        elif churn_prob >= 40:
            risk_level = "🟡 MEDIUM RISK"
            risk_color = "#f39c12"
            action = "⚠️ PROACTIVE OUTREACH: Schedule check-in call + offer bundle upgrade"
        else:
            risk_level = "🟢 LOW RISK"
            risk_color = "#2ecc71"
            action = "✅ STANDARD CARE: Continue regular engagement"

        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            st.markdown(f"""
            <div style="background-color: {risk_color}; padding: 30px; border-radius: 15px; text-align: center; color: white;">
                <h2>{risk_level}</h2>
                <h1 style="font-size: 4rem; margin: 10px 0;">{churn_prob:.0f}%</h1>
                <p style="font-size: 1.2rem;">Estimated Churn Probability</p>
            </div>
            """, unsafe_allow_html=True)

        st.markdown(f"""
        <div style="background-color: #f8f9fa; padding: 20px; border-radius: 10px; margin-top: 20px; border-left: 5px solid {risk_color};">
            <h3>🎯 Recommended Action</h3>
            <p style="font-size: 1.1rem;">{action}</p>
        </div>
        """, unsafe_allow_html=True)

        # Risk breakdown
        st.subheader("📊 Risk Factor Breakdown")
        risk_details = pd.DataFrame({
            'Factor': ['Contract Type', 'Tenure', 'Payment Method', 'Internet Service', 
                      'Online Security', 'Tech Support', 'Senior Citizen', 'Partner Status'],
            'Value': [contract, f"{tenure} months", payment, internet_service,
                     online_security, tech_support, senior, partner],
            'Risk Points': [
                3 if contract == 'Month-to-month' else 0.5 if contract == 'One year' else 0,
                2 if tenure < 12 else 0,
                2 if payment == 'Electronic check' else 0,
                1 if internet_service == 'Fiber optic' else 0,
                1 if online_security == 'No' else 0,
                1 if tech_support == 'No' else 0,
                1 if senior == 'Yes' else 0,
                1 if partner == 'No' else 0
            ]
        })
        st.dataframe(risk_details, use_container_width=True)


# ===================== PAGE 6: DATA EXPLORER =====================
elif page == "📋 Data Explorer":
    st.markdown('<div class="main-header">📋 Data Explorer</div>', unsafe_allow_html=True)

    if not df_filtered.empty:
        st.subheader("Raw Data Table")

        # Column selector
        all_cols = df_filtered.columns.tolist()
        selected_cols = st.multiselect("Select columns to display:", all_cols, default=all_cols[:10])

        # Search
        search_term = st.text_input("Search by CustomerID:", "")

        display_df = df_filtered[selected_cols]
        if search_term:
            display_df = display_df[display_df['CustomerID'].astype(str).str.contains(search_term, case=False)]

        st.dataframe(display_df, use_container_width=True)

        # Download
        csv = display_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download Filtered Data as CSV",
            data=csv,
            file_name='filtered_churn_data.csv',
            mime='text/csv'
        )

        # Summary statistics
        st.subheader("📈 Summary Statistics")
        st.write(display_df.describe())
    else:
        st.warning("No data available.")


# Footer
st.markdown("---")
st.markdown("<p style='text-align: center; color: #888;'>📊 Telco Churn Analytics Dashboard | Built with Streamlit</p>", unsafe_allow_html=True)
