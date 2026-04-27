import streamlit as st
import pandas as pd
import plotly.express as px
import os
import google.generativeai as genai

@st.cache_data
def load_data():
    # ตรวจสอบพาธไฟล์จากตำแหน่งปัจจุบันของสคริปต์
    current_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(current_dir, 'ไข้เลือดออก.csv')
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"ไม่พบไฟล์ข้อมูลที่: {file_path}")

    # อ่านไฟล์ csv พร้อมจัดการ encoding ภาษาไทย
    df = pd.read_csv(file_path, encoding='utf-8-sig', low_memory=False)
    
    # ล้างช่องว่าง whitespace เฉพาะคอลัมน์ที่เป็น String เพื่อเพิ่มประสิทธิภาพ
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = df[col].str.strip()

    # จัดการค่าว่างและเตรียมข้อมูลเบื้องต้น
    df['occupat'] = df['occupat'].fillna('ไม่ระบุ').replace('', 'ไม่ระบุ')
    df['race'] = df['race'].fillna('ไม่ระบุ').replace('', 'ไม่ระบุ')

    return df

@st.cache_data
def get_ai_insight(api_key, summary_text):
    try:
        genai.configure(api_key=api_key)

        # ค้นหาโมเดลที่ใช้งานได้จริง
        available_models = []
        try:
            for m in genai.list_models():
                if 'generateContent' in m.supported_generation_methods:
                    available_models.append(m.name)
        except Exception as list_err:
            return f"❌ ไม่สามารถดึงรายการโมเดลได้: {str(list_err)}\n\n**คำแนะนำ:** ตรวจสอบว่า API Key ถูกต้องและอินเทอร์เน็ตเข้าถึง Google ได้"
        
        # เลือกโมเดลที่ต้องการตามลำดับความสำคัญ
        target_model = None
        # เพิ่มรุ่น 2.5 และ 2.0 เข้าไปในรายการเพื่อให้ตรงกับที่ API Key ของคุณรองรับ
        preferred_list = [
            'models/gemini-2.5-flash', 
            'models/gemini-2.0-flash', 
            'models/gemini-1.5-flash', 
            'models/gemini-1.5-pro', 
            'models/gemini-pro'
        ]
        for preferred in preferred_list:
            if preferred in available_models:
                target_model = preferred
                break
        
        if not target_model:
            found_models = ", ".join(available_models) if available_models else "ไม่พบเลย"
            return f"❌ ไม่พบโมเดลที่ต้องการใน API Key นี้\n\n**โมเดลที่ตรวจพบ:** {found_models}\n\n**วิธีแก้:** โปรดใช้ API Key ใหม่จาก Google AI Studio"

        model = genai.GenerativeModel(target_model)
        prompt = f"ในฐานะนักระบาดวิทยาอาวุโส วิเคราะห์ข้อมูลไข้เลือดออกนี้และสรุปสั้นๆ เป็นข้อๆ พร้อมคำแนะนำ: {summary_text}"
        
        response = model.generate_content(prompt)
        return response.text
        
    except Exception as e:
        return f"❌ AI Connection Error: {str(e)}\n\n**คำแนะนำ:** หากยังขึ้น 404 ให้ลองกดปุ่ม 'C' บนคีย์บอร์ดในหน้า Dashboard เพื่อล้าง Cache ข้อมูลเก่าครับ"

def main():
    # ตั้งค่าหน้าเว็บ Dashboard ภายใน main function เพื่อเลี่ยง Warning
    st.set_page_config(page_title="Dengue Fever Dashboard", layout="wide")

    # Custom CSS เพื่อให้ดูเป็นเว็บไซต์ระดับมืออาชีพ
    st.markdown("""
        <style>
        .stApp { background-color: #0e1117; }
        [data-testid="stMetricValue"] { font-size: 1.8rem; color: #00d4ff; }
        .st-expander { border: 1px solid #31333f; border-radius: 10px; }
        </style>
    """, unsafe_allow_html=True)

    try:
        df = load_data()
    except Exception as e:
        st.error(f"ไม่สามารถโหลดข้อมูลได้: {e}")
        st.info("💡 คำแนะนำ: ตรวจสอบว่าไฟล์ 'ไข้เลือดออก.csv' อยู่ในโฟลเดอร์เดียวกับสคริปต์นี้หรือไม่")
        return

    st.title("📊 แดชบอร์ดวิเคราะห์ข้อมูลผู้ป่วยไข้เลือดออก")
    st.markdown("ข้อมูลภาพรวมสถานการณ์ผู้ป่วยในพื้นที่ภาคใต้")

    # ส่วนของ Sidebar สำหรับกรองข้อมูล (Filters)
    st.sidebar.header("ตัวกรองข้อมูล")
    # ย้าย API Key มาไว้ด้านบนสุดของ Sidebar เพื่อให้ใช้งานง่ายและคงที่
    api_key = st.sidebar.text_input("Gemini API Key", placeholder="ใส่ API Key ของคุณที่นี่...", type="password")
    
    selected_pro = st.sidebar.multiselect("เลือกจังหวัด", options=df['pro'].unique(), default=df['pro'].unique())
    selected_disease = st.sidebar.multiselect("เลือกประเภทโรค", options=df['disease'].unique(), default=df['disease'].unique())

    # กรองข้อมูลตามที่เลือก
    mask = (df['pro'].isin(selected_pro)) & (df['disease'].isin(selected_disease))
    filtered_df = df[mask].copy()

    # รวมกลุ่มอาชีพที่เกี่ยวข้องกับนักเรียนและนักศึกษาเข้าด้วยกัน (ป้องกันปัญหาลำดับข้อมูลเปลี่ยน)
    student_mask = filtered_df['occupat'].str.contains('นักเรียน|นักศึกษา', na=False)
    filtered_df.loc[student_mask, 'occupat'] = 'กลุ่มนักเรียน/นักศึกษา'

    # ส่วนของ Sidebar สำหรับเครื่องมือ
    st.sidebar.divider()
    st.sidebar.subheader("💾 เครื่องมือ")
    csv_data = filtered_df.to_csv(index=False).encode('utf-8-sig')
    st.sidebar.download_button(
        label="ดาวน์โหลดข้อมูลที่กรอง (CSV)",
        data=csv_data,
        file_name='filtered_dengue_data.csv',
        mime='text/csv',
    )

    # --- ส่วนของ AI Analysis ---
    if not filtered_df.empty:
        with st.expander("🤖 AI-Powered Situation Analysis (วิเคราะห์สถานการณ์โดย AI)", expanded=True):
            # เตรียมข้อมูลสรุปเพื่อส่งให้ AI
            top_pro_name = filtered_df['pro'].value_counts().idxmax()
            main_age = filtered_df['ageg'].value_counts().idxmax()
            main_occ = filtered_df['occupat'].mode()[0]
            dhf_cases = len(filtered_df[filtered_df['disease'] == 'DHF'])
            dss_cases = len(filtered_df[filtered_df['disease'] == 'DSS'])
            gender_stats = filtered_df['gender'].value_counts().to_dict()
            
            stats_summary = (
                f"จำนวนผู้ป่วยรวม {len(filtered_df)} ราย. "
                f"จังหวัดที่ระบาดหนักที่สุด: {top_pro_name}. "
                f"กลุ่มอายุที่พบมากที่สุด: {main_age} ปี. "
                f"อาชีพหลัก: {main_occ}. "
                f"สถิติความรุนแรง: DHF {dhf_cases} ราย, DSS (วิกฤต) {dss_cases} ราย. "
                f"สัดส่วนเพศ: {gender_stats}."
            )
            
            if api_key:
                with st.spinner("AI กำลังประมวลผลข้อมูลระบาดวิทยา..."):
                    ai_report = get_ai_insight(api_key, stats_summary)
                    st.markdown(ai_report)
            else:
                st.info("💡 กรุณาใส่ Gemini API Key ในแถบเครื่องมือด้านซ้ายเพื่อรับการวิเคราะห์เจาะลึกจาก AI")
    # --------------------------

    # แสดงตัวเลขสถิติเบื้องต้น (KPIs)
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("จำนวนผู้ป่วยทั้งหมด", f"{len(filtered_df)} ราย")
    with col2:
        dss_count = len(filtered_df[filtered_df['disease'] == 'DSS'])
        st.metric("เคสวิกฤต (DSS)", f"{dss_count} ราย", delta="อันตรายสูง", delta_color="inverse")
    with col3:
        top_job = filtered_df['occupat'].mode()[0] if not filtered_df.empty else "N/A"
        st.metric("อาชีพที่พบมากที่สุด", top_job)
    with col4:
        top_pro = filtered_df['pro'].value_counts().idxmax() if not filtered_df.empty else "N/A"
        st.metric("จังหวัดที่ระบาดหนักที่สุด", top_pro)
    with col5:
        dhf_df = filtered_df[filtered_df['disease'] == 'DHF']
        top_dhf_pro = dhf_df['pro'].value_counts().idxmax() if not dhf_df.empty else "N/A"
        st.metric("จังหวัดที่ DHF สูงสุด", top_dhf_pro)

    st.divider()

    # การแสดงผลด้วยกราฟ
    row1_col1, row1_col2 = st.columns(2)

    with row1_col1:
        # กราฟแสดงอาชีพที่ป่วยมากที่สุด
        st.subheader("10 อันดับอาชีพที่ป่วยสูงสุด (รวมกลุ่มนักเรียน/นักศึกษา)")
        occ_counts = filtered_df['occupat'].value_counts().nlargest(10).reset_index()
        occ_counts.columns = ['อาชีพ', 'จำนวนผู้ป่วย']
        fig_occ = px.bar(occ_counts, x='จำนวนผู้ป่วย', y='อาชีพ', orientation='h', # เปลี่ยนจาก Reds เป็น Viridis
                         color='อาชีพ', # เปลี่ยนให้สีแยกตามอาชีพ
                         color_discrete_sequence=px.colors.qualitative.Plotly, # ใช้ชุดสีแบบแยกประเภท
                         template="plotly_dark") # ใช้ธีมสีเข้ม
        fig_occ.update_layout(yaxis={'categoryorder':'total ascending'}) # เรียงจากมากไปน้อย
        st.plotly_chart(fig_occ, width='stretch')
        
        if not occ_counts.empty:
            top_occ_name = occ_counts.iloc[0]['อาชีพ']
            top_occ_pct = (occ_counts.iloc[0]['จำนวนผู้ป่วย'] / len(filtered_df)) * 100
            st.info(f"💡 **สรุป:** กลุ่มอาชีพหลักคือ **{top_occ_name}** คิดเป็น **{top_occ_pct:.1f}%** ของเคสที่เลือก")

    with row1_col2:
        # กราฟสัดส่วนเพศ
        st.subheader("สัดส่วนเพศผู้ป่วย")
        fig_gender = px.pie(filtered_df, names='gender', hole=0.4,
                            color='gender',
                            color_discrete_map={'ชาย': '#ADD8E6', 'หญิง': '#FFB6C1'},
                            template="plotly_dark")
        st.plotly_chart(fig_gender, width='stretch')
        
        if not filtered_df.empty:
            gender_main = filtered_df['gender'].value_counts().idxmax()
            st.info(f"💡 **สรุป:** พบผู้ป่วยเพศ **{gender_main}** มากกว่าอีกเพศในกลุ่มข้อมูลนี้")

    row2_col1, row2_col2 = st.columns(2)
    with row2_col1:
        # กราฟกลุ่มอายุ
        st.subheader("การกระจายตามกลุ่มอายุ")
        
        # ปรับปรุงการเรียงลำดับช่วงอายุให้ถูกต้อง (0-4 -> 5-9 -> 10-14)
        def age_sort_key(age_str):
            if '70' in str(age_str): return 70
            try:
                return int(str(age_str).split('-')[0])
            except:
                return 999

        unique_ages = filtered_df['ageg'].unique()
        age_order = sorted(unique_ages, key=age_sort_key)
        
        fig_age = px.histogram(
            filtered_df, x='ageg', color='disease', 
            barmode='group', category_orders={"ageg": age_order},
            color_discrete_map={'DF': '#2ecc71', 'DHF': '#f1c40f', 'DSS': '#e74c3c'},
            template="plotly_dark"
        )
        st.plotly_chart(fig_age, width='stretch')
        
        if not filtered_df.empty:
            main_age = filtered_df['ageg'].value_counts().idxmax()
            st.info(f"💡 **สรุป:** กลุ่มอายุที่ต้องเฝ้าระวังสูงสุดคือช่วง **{main_age} ปี**")

    with row2_col2:
        # กราฟแยกตามประเภทการรักษา
        st.subheader("ประเภทการเข้ารับรักษา (IPD/OPD)")
        type_counts = filtered_df['typept2'].value_counts().reset_index()
        type_counts.columns = ['ประเภท', 'จำนวน']
        fig_type = px.bar(type_counts, x='ประเภท', y='จำนวน', color='ประเภท',
                         color_discrete_map={'ผู้ป่วยใน': '#EF553B', 'ผู้ป่วยนอก': '#636EFA'},
                         template="plotly_dark")
        st.plotly_chart(fig_type, width='stretch')
        
        if not type_counts.empty:
            main_type = type_counts.iloc[0]['ประเภท']
            st.info(f"💡 **สรุป:** ผู้ป่วยส่วนใหญ่ถูกจัดอยู่ในกลุ่ม **{main_type}**")

    # เพิ่มส่วนวิเคราะห์เชิงลึก: สัญชาติ และ Heatmap
    row3_col1, row3_col2 = st.columns([1, 2])

    with row3_col1:
        st.subheader("🌐 สัดส่วนสัญชาติ")
        race_counts = filtered_df['race'].value_counts().reset_index()
        race_counts.columns = ['สัญชาติ', 'จำนวนผู้ป่วย']
        
        fig_race = px.bar(race_counts, x='สัญชาติ', y='จำนวนผู้ป่วย',
                          color='สัญชาติ',
                          text_auto=True,
                          color_discrete_sequence=px.colors.qualitative.Plotly, # เปลี่ยนจาก Safe เป็น Plotly
                          template="plotly_dark")
        st.plotly_chart(fig_race, width='stretch')
        
        if not race_counts.empty:
            main_race = race_counts.iloc[0]['สัญชาติ']
            st.info(f"💡 **สรุป:** สัญชาติ **{main_race}** มีสัดส่วนผู้ป่วยสูงสุดในพื้นที่")

    with row3_col2:
        st.subheader("🌡️ ความสัมพันธ์: ช่วงอายุ vs ความรุนแรง (Stacked Bar)")
        fig_age_severity = px.histogram(
            filtered_df, x='ageg', color='disease',
            category_orders={"ageg": age_order, "disease": ["DF", "DHF", "DSS"]},
            barmode='stack', text_auto=True,
            color_discrete_map={'DF': '#2ecc71', 'DHF': '#f1c40f', 'DSS': '#e74c3c'},
            template="plotly_dark",
            labels={'ageg': 'ช่วงอายุ', 'count': 'จำนวนผู้ป่วย', 'disease': 'ความรุนแรง'}
        )
        st.plotly_chart(fig_age_severity, width='stretch')
        
        severe_cases = filtered_df[filtered_df['disease'].isin(['DHF', 'DSS'])]
        if not severe_cases.empty:
            top_severe_age = severe_cases['ageg'].value_counts().idxmax()
            st.info(f"💡 **สรุป:** เคสอาการรุนแรง (DHF/DSS) พบมากที่สุดในกลุ่มอายุ **{top_severe_age} ปี**")

    st.divider()

    # กราฟ 5 อันดับจังหวัดที่ระบาดหนักที่สุด (จำนวนผู้ป่วยรวม)
    st.subheader("📍 5 อันดับจังหวัดที่ระบาดหนักที่สุด (จำนวนผู้ป่วยรวม)")
    
    # ดึงรายชื่อ 5 อันดับจังหวัดที่มีเคสรวมสูงสุด
    top_5_provinces = filtered_df['pro'].value_counts().nlargest(5).index
    
    # กรองข้อมูลเฉพาะ 5 จังหวัดท็อป เพื่อใช้ในกราฟถัดไป
    df_top5 = filtered_df[filtered_df['pro'].isin(top_5_provinces)]
    
    # นับจำนวนผู้ป่วยรวมใน 5 อันดับจังหวัด
    pro_total_counts = df_top5['pro'].value_counts().reindex(top_5_provinces).reset_index()
    pro_total_counts.columns = ['จังหวัด', 'จำนวนผู้ป่วย']
    
    fig_pro = px.bar(
        pro_total_counts, x='จังหวัด', y='จำนวนผู้ป่วย',
        color='จังหวัด', # เปลี่ยนมาใช้สีแยกตามจังหวัด
        color_discrete_sequence=px.colors.qualitative.Vivid, # ใช้ชุดสีที่มีความสดใสสูง
        text_auto=True,
        labels={'จังหวัด': 'จังหวัด', 'จำนวนผู้ป่วย': 'จำนวนผู้ป่วย'},
        template="plotly_dark"
    )
    fig_pro.update_layout(xaxis_title="จังหวัด", yaxis_title="จำนวนผู้ป่วย (ราย)")
    st.plotly_chart(fig_pro, width='stretch')
    
    if not pro_total_counts.empty:
        top_pro_name = pro_total_counts.iloc[0]['จังหวัด']
        st.info(f"💡 **สรุป:** จังหวัด **{top_pro_name}** มีสถานการณ์การระบาดหนาแน่นที่สุด")

    # กราฟเจาะลึกช่วงอายุใน 5 อันดับจังหวัดที่มีการระบาดสูงสุด
    st.subheader("👥 สัดส่วนช่วงอายุใน 5 อันดับจังหวัดที่ระบาดหนักที่สุด")
    fig_age_dist = px.histogram(
        df_top5, x='pro', color='ageg',
        category_orders={"pro": top_5_provinces, "ageg": age_order},
        barmode='group', # แยกแท่งตามช่วงอายุเพื่อให้เห็น 'ฐานใหญ่' ของแต่ละจังหวัด
        text_auto=True,
        template="plotly_dark",
        labels={'pro': 'จังหวัด', 'ageg': 'ช่วงอายุ', 'count': 'จำนวนผู้ป่วย'}
    )
    st.plotly_chart(fig_age_dist, width='stretch')
    
    if not df_top5.empty:
        overall_age_trend = df_top5['ageg'].value_counts().idxmax()
        st.info(f"💡 **สรุป:** ใน 5 จังหวัดหลัก กลุ่มอายุ **{overall_age_trend} ปี** คือกลุ่มเสี่ยงที่พบจำนวนเคสสูงสุด")

    st.divider()

    # ส่วนวิเคราะห์เจาะลึกกรณีสงขลา (จัดวางไว้ก่อนตารางข้อมูลดิบ)
    if "สงขลา" in filtered_df['pro'].values:
        sk_df = filtered_df[filtered_df['pro'] == 'สงขลา']
        sk_cases = len(sk_df)
        sk_top_job = sk_df['occupat'].mode()[0] if not sk_df.empty else "ไม่ระบุ"
        
        st.subheader("🔍 เจาะลึกกรณีศึกษา: ทำไมจังหวัดสงขลาจึงมีการระบาดหนัก?")
        st.markdown(f"""
        จากการวิเคราะห์ข้อมูลเชิงสถิติในกลุ่มตัวอย่างพบว่า **จังหวัดสงขลา** เป็นพื้นที่ระบาดสำคัญเนื่องจากปัจจัยดังนี้:
        1. **ความหนาแน่นของสถานศึกษา:** กลุ่มอาชีพหลักที่พบในสงขลาคือ **{sk_top_job}** ซึ่งสงขลาเป็นศูนย์กลางการศึกษาของภาคใต้ การที่นักเรียนอยู่รวมกันในโรงเรียนช่วงกลางวันเป็นปัจจัยเสี่ยงสูงในการแพร่เชื้อโดยยุงลาย
        2. **ลักษณะความเป็นเมืองหนาแน่น:** พื้นที่อย่างหาดใหญ่และตัวเมืองสงขลามีประชากรอาศัยหนาแน่นและมีการเคลื่อนย้ายประชากรสูง (Migrant population) ทำให้การควบคุมการแพร่ระบาดทำได้ยากกว่าพื้นที่ชนบท
        3. **สภาพภูมิอากาศเฉพาะถิ่น:** พื้นที่ภาคใต้ตอนล่างมีฝนตกชุกเกือบตลอดปี (ฝนแปดแดดสี่) ทำให้มีน้ำขังตามภาชนะต่างๆ ในเขตเมืองตลอดเวลา ซึ่งเป็นแหล่งเพาะพันธุ์ยุงลายที่สำคัญ
        """)
        st.info(f"📊 ปัจจุบันในชุดข้อมูลที่เลือก พบผู้ป่วยในสงขลาทั้งหมด {sk_cases} ราย")

    st.divider()

    # ส่วนแนวทางการป้องกันและแก้ไขปัญหา
    st.subheader("🛡️ แนวทางการป้องกันและแก้ไขปัญหาการระบาด")
    
    p_col1, p_col2 = st.columns(2)
    
    with p_col1:
        st.markdown("### 🏠 สำหรับครัวเรือน (มาตรการ 5ป. 1ข.)")
        st.markdown("""
        *   **ปิด:** ปิดฝาภาชนะเก็บน้ำให้มิดชิดป้องกันยุงลงไปวางไข่
        *   **เปลี่ยน:** เปลี่ยนน้ำในแจกัน หรือภาชนะทุก 7 วันเพื่อตัดวงจรลูกน้ำ
        *   **ปล่อย:** ปล่อยปลากินลูกน้ำในอ่างหรือภาชนะที่ไม่สามารถปิดฝาได้
        *   **ปรับปรุง:** ปรับปรุงสิ่งแวดล้อมรอบบ้าน ให้สะอาด โปร่ง โล่ง ไม่เป็นที่เกาะพักของยุง
        *   **ปฏิบัติ:** ปฏิบัติสม่ำเสมอทุกสัปดาห์จนเป็นนิสัย
        *   **ขัด:** ขัดล้างขอบภาชนะเพื่อกำจัดไข่ยุงลายที่เกาะอยู่
        """)

    with p_col2:
        st.markdown("### 🏫 สำหรับสถานศึกษา (กลุ่มเสี่ยงสูงสุด)")
        st.markdown("""
        *   **สวมเสื้อผ้าแขนยาว/ทายากันยุง:** เนื่องจากยุงลายมักออกหากินในช่วงกลางวันซึ่งเด็กอยู่ในโรงเรียน
        *   **Big Cleaning Day:** จัดกิจกรรมกำจัดแหล่งเพาะพันธุ์ยุงในโรงเรียนทุกสัปดาห์ (วันศุกร์)
        *   **คัดกรองอาการ:** ครูประจำชั้นควรสังเกตอาการนักเรียน หากพบเด็กมีไข้สูงเฉียบพลันเกิน 2 วัน ให้รีบแนะนำผู้ปกครองพาไปพบแพทย์
        """)

    st.warning("⚠️ **คำเตือนสำคัญ:** หากมีไข้สูงเฉียบพลัน **ห้ามซื้อยากลุ่มแอสไพรินและไอบูโพรเฟนรับประทานเอง** เพราะอาจทำให้เลือดออกภายในรุนแรงและเกิดภาวะช็อก (DSS) ได้")

    st.divider()

    # เพิ่มส่วนแสดงข้อมูลดิบ
    with st.expander("See Raw Data (ดูข้อมูลดิบ)"):
        st.markdown("ข้อมูลที่แสดงด้านล่างเป็นข้อมูลที่ผ่านการกรองตามเงื่อนไขที่คุณเลือกไว้")
        st.dataframe(filtered_df, width='stretch')

if __name__ == "__main__":
    # ป้องกัน Warning: missing ScriptRunContext หากเผลอรันด้วย python ปกติ
    import sys
    if st.runtime.exists():
        main()
    else:
        print("\n[!] Error: โปรดรันไฟล์นี้ด้วยคำสั่งด้านล่างใน Terminal:\npython -m streamlit run dashboard.py\n")