import json
from pathlib import Path
from io import StringIO, BytesIO
import time

import streamlit as st
import pandas as pd
import numpy as np
import networkx as nx
import plotly.express as px
import plotly.graph_objects as go
from Bio import SeqIO, Align
from Bio.PDB import PDBParser
from scipy.stats import ttest_ind
from scipy.cluster.hierarchy import linkage, leaves_list
from statsmodels.stats.multitest import multipletests

# نسخه ۸: رابط فارسی + ذخیره فایل‌ها روی رایانه
st.set_page_config(page_title="سامانه تحلیل ژن", page_icon="🧬", layout="wide")

# پیش‌بارگذار آغاز برنامه؛ فقط یک‌بار در هر نشست نمایش داده می‌شود
if "_startup_preloader_shown" not in st.session_state:
    loader = st.empty()
    loader.markdown("""
    <style>
    .gene-preloader{position:fixed;inset:0;z-index:999999;background:#050505;
      display:flex;flex-direction:column;align-items:center;justify-content:center;
      color:#fff;text-align:center}
    .gene-preloader .spinner{width:54px;height:54px;border:5px solid #333;
      border-top:5px solid #00d9ff;border-radius:50%;animation:gene-spin 1s linear infinite;
      margin:22px auto}
    .gene-preloader .bismillah{font-size:25px;font-weight:700;color:#00d9ff;margin-bottom:8px}
    .gene-preloader .subtitle{font-size:15px;color:#ddd}
    @keyframes gene-spin{to{transform:rotate(360deg)}}
    </style>
    <div class="gene-preloader">
      <div class="bismillah">بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ</div>
      <div class="spinner"></div>
      <div class="subtitle">در حال آماده‌سازی سامانه تحلیل ژن...</div>
    </div>
    """, unsafe_allow_html=True)
    time.sleep(1.4)
    loader.empty()
    st.session_state["_startup_preloader_shown"] = True


ROOT = Path(__file__).resolve().parent
STORE = ROOT / "saved_data"
STORE.mkdir(exist_ok=True)
META = STORE / "files.json"

st.markdown("""
<style>
.stApp,[data-testid="stAppViewContainer"]{background:#050505;color:#fff}
[data-testid="stSidebar"]{background:#101010}
[data-testid="stHeader"]{background:#050505}
h1,h2,h3,h4,p,label,span{color:#f5f5f5}
[data-testid="stMetric"]{background:#151515;border:1px solid #333;padding:14px;border-radius:10px}
.stButton button,.stDownloadButton button{background:#00bcd4;color:#050505;border:0;border-radius:8px;font-weight:bold}
[data-testid="stFileUploader"]{background:#111;border:1px solid #333;border-radius:10px;padding:8px}
</style>
""", unsafe_allow_html=True)

def meta_read():
    try:
        return json.loads(META.read_text(encoding="utf-8")) if META.exists() else {}
    except Exception:
        return {}

def saved_path(kind):
    name = meta_read().get(kind)
    p = STORE / name if name else None
    return p if p and p.exists() else None

def save_file(kind, uploaded):
    ext = Path(uploaded.name).suffix.lower()
    names = {
        "reference":"reference.fasta",
        "sample":"sample.fasta",
        "network":"gene_network.csv",
        "annotation":"gene_annotation" + ext,
        "structure":"dna_structure.pdb"
    }
    if kind == "annotation" and ext not in [".gff", ".gff3", ".gtf"]:
        raise ValueError("فایل حاشیه‌نویسی باید GFF، GFF3 یا GTF باشد.")
    if kind == "structure" and ext != ".pdb":
        raise ValueError("ساختار مولکولی باید فایل PDB باشد.")
    if kind == "expression":
        if ext not in [".csv",".xlsx",".xls"]:
            raise ValueError("فایل بیان ژن باید CSV یا Excel باشد.")
        name = "expression_matrix" + ext
        for old in STORE.glob("expression_matrix.*"):
            old.unlink(missing_ok=True)
    else:
        name = names[kind]
    p = STORE / name
    p.write_bytes(uploaded.getvalue())
    m = meta_read()
    m[kind] = name
    META.write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    return p

def delete_file(kind):
    m = meta_read()
    name = m.pop(kind, None)
    if name:
        (STORE / name).unlink(missing_ok=True)
    if kind == "expression":
        for p in STORE.glob("expression_matrix.*"):
            p.unlink(missing_ok=True)
    META.write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")

def fasta_read(path):
    records = list(SeqIO.parse(str(path), "fasta"))
    if not records:
        raise ValueError("فایل FASTA معتبر یا دارای توالی نیست.")
    seq = str(records[0].seq).upper()
    if not seq or any(x not in "ATGCN" for x in seq):
        raise ValueError("توالی فقط باید شامل A، T، G، C و N باشد.")
    return seq

def expression_read(path):
    df = pd.read_csv(path) if path.suffix.lower()==".csv" else pd.read_excel(path)
    if "Gene" not in df.columns:
        raise ValueError("فایل باید ستونی با نام Gene داشته باشد.")
    return df

def network_analyze(df):
    if not {"source","target"}.issubset(df.columns):
        raise ValueError("ستون‌های source و target در فایل لازم هستند.")
    g = nx.from_pandas_edgelist(df, source="source", target="target")
    if not g.number_of_nodes():
        raise ValueError("شبکه خالی است.")
    d = dict(g.degree())
    b = nx.betweenness_centrality(g)
    c = nx.closeness_centrality(g)
    out = pd.DataFrame({"Gene":list(g.nodes()),"Degree":[d[x] for x in g.nodes()],
                        "Betweenness":[b[x] for x in g.nodes()],
                        "Closeness":[c[x] for x in g.nodes()]})
    return g,out

def mutation_compare(ref, sample):
    al = Align.PairwiseAligner()
    al.mode="global"; al.match_score=2; al.mismatch_score=-1
    al.open_gap_score=-5; al.extend_gap_score=-1
    ix = al.align(ref,sample)[0].indices
    rows=[]; rp=sp=matches=0
    for i in range(ix.shape[1]):
        a,b=ix[0,i],ix[1,i]
        if a==-1:
            rows.append({"نوع تغییر":"درج","موقعیت مرجع":rp,"موقعیت نمونه":sp+1,"باز مرجع":"-","باز نمونه":sample[sp]}); sp+=1
        elif b==-1:
            rows.append({"نوع تغییر":"حذف","موقعیت مرجع":rp+1,"موقعیت نمونه":sp,"باز مرجع":ref[rp],"باز نمونه":"-"}); rp+=1
        else:
            if ref[rp]!=sample[sp]:
                rows.append({"نوع تغییر":"جایگزینی (SNP)","موقعیت مرجع":rp+1,"موقعیت نمونه":sp+1,"باز مرجع":ref[rp],"باز نمونه":sample[sp]})
            else: matches+=1
            rp+=1; sp+=1
    return pd.DataFrame(rows), matches/max(1,ix.shape[1])*100

def expression_analyze(df, controls, patients):
    rows=[]
    for _,r in df.iterrows():
        x=pd.to_numeric(r[controls],errors="coerce").dropna().values
        y=pd.to_numeric(r[patients],errors="coerce").dropna().values
        if len(x)<2 or len(y)<2 or np.any(x<0) or np.any(y<0): continue
        lx,ly=np.log2(x+1),np.log2(y+1)
        _,p=ttest_ind(ly,lx,equal_var=False,nan_policy="omit")
        rows.append({"Gene":str(r["Gene"]),"میانگین کنترل":np.mean(x),"میانگین بیمار":np.mean(y),
                     "Log2 Fold Change":np.mean(ly)-np.mean(lx),"P-value":p})
    res=pd.DataFrame(rows)
    if res.empty: return res
    ok=res["P-value"].notna()
    res["Adjusted P-value"]=np.nan
    if ok.any(): res.loc[ok,"Adjusted P-value"]=multipletests(res.loc[ok,"P-value"],method="fdr_bh")[1]
    res["وضعیت بیان"]="معنی‌دار نیست"
    sig=res["Adjusted P-value"]<.05
    res.loc[sig & (res["Log2 Fold Change"]>0),"وضعیت بیان"]="افزایش بیان"
    res.loc[sig & (res["Log2 Fold Change"]<0),"وضعیت بیان"]="کاهش بیان"
    return res.sort_values("Adjusted P-value",na_position="last")


def parse_annotation(path):
    """خواندن ساده و شفاف ویژگی‌های ژنی از GFF3/GTF."""
    rows = []
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 9:
                continue
            chrom, source, feature, start, end, score, strand, phase, attrs = parts
            if feature.lower() not in ("gene", "transcript", "mrna", "exon", "intron", "cds"):
                continue
            info = {}
            for item in attrs.strip().strip(";").split(";"):
                if not item.strip():
                    continue
                if "=" in item:
                    k, v = item.split("=", 1)
                elif " " in item:
                    k, v = item.strip().split(" ", 1)
                    v = v.strip().strip('"')
                else:
                    continue
                info[k.strip()] = v.strip().strip('"')
            gene_id = (info.get("gene_id") or info.get("ID") or info.get("Parent")
                       or info.get("Name") or info.get("gene_name"))
            gene_name = (info.get("gene_name") or info.get("Name") or info.get("gene")
                         or info.get("gene_id") or info.get("Parent") or gene_id)
            try:
                start_i, end_i = int(start), int(end)
            except ValueError:
                continue
            rows.append({
                "Gene": str(gene_name or gene_id or "نامشخص"),
                "Gene ID": str(gene_id or gene_name or "نامشخص"),
                "Chromosome": chrom,
                "Start": start_i,
                "End": end_i,
                "Length": max(0, end_i - start_i + 1),
                "Strand": strand,
                "Feature": feature
            })
    if not rows:
        raise ValueError("هیچ ویژگی gene/transcript/mRNA قابل خواندن در فایل پیدا نشد.")
    return pd.DataFrame(rows).drop_duplicates()


def pdb_atoms(path, max_atoms=3500):
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("uploaded_structure", str(path))
    atoms = list(structure.get_atoms())
    if not atoms:
        raise ValueError("در فایل PDB اتمی پیدا نشد.")
    if len(atoms) > max_atoms:
        step = int(np.ceil(len(atoms) / max_atoms))
        atoms = atoms[::step]
    xyz = np.array([a.coord for a in atoms], dtype=float)
    elements = [str(a.element or a.name[:1]).upper() for a in atoms]
    names = [f"{a.get_parent().get_resname()} {a.get_parent().id[1]} | {a.name}" for a in atoms]
    return xyz, elements, names


def gene_annotation_for_name(annotation_df, gene_name):
    if annotation_df is None or annotation_df.empty:
        return pd.DataFrame()
    target = str(gene_name).strip().upper()
    mask = (
        annotation_df["Gene"].astype(str).str.upper().eq(target)
        | annotation_df["Gene ID"].astype(str).str.upper().eq(target)
    )
    return annotation_df.loc[mask]


# منوی فارسی
pages=["داشبورد","بارگذاری و مدیریت فایل‌ها","تحلیل توالی DNA","تحلیل جهش‌ها",
       "تحلیل بیان ژن","نقشه حرارتی و خوشه‌بندی ژن‌ها","تحلیل شبکه ژنی","غنی‌سازی مسیرهای زیستی (GO/KEGG)",
       "گزارش‌گیری PDF و Excel","ماژول‌ها و خوشه‌های شبکه ژنی","نمایش سه‌بعدی شبکه ژنی","نمایش سه‌بعدی DNA",
       "شناسنامه و اطلاعات ژن‌ها","مدیریت نتایج ذخیره‌شده","تحلیل اثر احتمالی جهش‌ها",
       "مرحله ۱۸ — ارتباط ژن و بیماری","مرحله ۱۹ — نمایش سه‌بعدی پیشرفته","مرحله ۲۰ — اعتبارسنجی و کنترل کیفیت"]
st.sidebar.title("🧬 سامانه تحلیل ژن")
st.sidebar.caption("نسخه جامع مراحل ۱۷ تا ۲۰ | رابط فارسی")
page=st.sidebar.radio("انتخاب بخش",pages)
st.sidebar.markdown("---")
st.sidebar.subheader("وضعیت فایل‌ها")
for k,label in [("reference","DNA مرجع"),("sample","DNA نمونه"),("network","شبکه ژنی"),("expression","بیان ژن"),("annotation","حاشیه‌نویسی ژن"),("structure","ساختار PDB")]:
    if saved_path(k): st.sidebar.success(label+" — ذخیره شده")
    else: st.sidebar.caption(label+" — موجود نیست")
st.sidebar.caption("فایل‌ها در پوشه saved_data کنار main.py نگهداری می‌شوند.")

# داشبورد
if page=="داشبورد":
    st.title("🧬 سامانه تحلیل ژن و شبکه‌های زیستی")
    st.subheader("خوش آمدید")
    st.write("سامانه‌ای آموزشی برای بررسی توالی DNA، جهش‌ها، بیان ژن و شبکه‌های ژنی.")
    a,b,c=st.columns(3); a.metric("بخش‌های برنامه","۲۰"); b.metric("نسخه","۲۰.۰"); c.metric("ذخیره فایل","فعال")
    st.markdown("""### امکانات
- ذخیره فایل‌ها حتی پس از بستن و اجرای دوباره برنامه
- تحلیل توالی DNA و محتوای GC
- مقایسه توالی مرجع و نمونه
- مقایسه بیان ژن بین گروه کنترل و بیمار
- تحلیل شاخص‌های شبکه ژنی
- نمایش سه‌بعدی شبکه ژنی و مدل DNA وابسته به FASTA/PDB
- شناسنامه ژن با استفاده از GFF3/GTF، شبکه و ماتریس بیان
- تحلیل غنی‌سازی مسیرهای زیستی GO و KEGG
- نقشه حرارتی (Heatmap) و خوشه‌بندی ژن‌ها و نمونه‌ها""")

# آپلود و مدیریت
elif page=="بارگذاری و مدیریت فایل‌ها":
    st.title("📁 بارگذاری و مدیریت فایل‌ها")
    st.info("پس از ذخیره، فایل‌ها در پوشه saved_data باقی می‌مانند؛ حتی اگر برنامه را ببندی.")
    specs=[("reference","DNA مرجع","فایل FASTA مرجع",["fasta","fa"]),
           ("sample","DNA نمونه","فایل FASTA نمونه",["fasta","fa"]),
           ("network","شبکه ژنی","CSV شامل ستون‌های source و target",["csv"]),
           ("expression","ماتریس بیان ژن","CSV یا Excel",["csv","xlsx","xls"])]
    for kind,title,label,types in specs:
        st.markdown("---"); st.subheader(title)
        p=saved_path(kind)
        if p:
            st.success("فایل ذخیره‌شده: "+p.name)
            if st.button("حذف فایل "+title,key="del_"+kind):
                delete_file(kind); st.rerun()
        else: st.warning("هنوز فایلی ذخیره نشده است.")
        up=st.file_uploader(label,type=types,key="up_"+kind)
        if up and st.button("ذخیره "+title,key="save_"+kind):
            try:
                if kind in ["reference","sample"]:
                    rec=list(SeqIO.parse(StringIO(up.getvalue().decode("utf-8")),"fasta"))
                    if not rec: raise ValueError("فایل FASTA معتبر نیست.")
                    seq=str(rec[0].seq).upper()
                    if not seq or any(x not in "ATGCN" for x in seq): raise ValueError("حروف توالی نامعتبر است.")
                elif kind=="network":
                    check=pd.read_csv(up)
                    if not {"source","target"}.issubset(check.columns): raise ValueError("ستون‌های source و target لازم هستند.")
                    up.seek(0)
                elif kind=="annotation":
                    if Path(up.name).suffix.lower() not in [".gff",".gff3",".gtf"]:
                        raise ValueError("فایل باید GFF، GFF3 یا GTF باشد.")
                elif kind=="structure":
                    if Path(up.name).suffix.lower() != ".pdb":
                        raise ValueError("فایل باید PDB باشد.")
                else:
                    check=pd.read_csv(up) if Path(up.name).suffix.lower()==".csv" else pd.read_excel(up)
                    if "Gene" not in check.columns: raise ValueError("ستون Gene در فایل لازم است.")
                    up.seek(0)
                p=save_file(kind,up); st.success("ذخیره شد: "+p.name); st.rerun()
            except Exception as e: st.error(str(e))
    st.caption("برای نگهداری فایل‌ها، پوشه saved_data را حذف نکن.")

# توالی DNA
elif page=="تحلیل توالی DNA":
    st.title("🧬 تحلیل توالی DNA")
    p=saved_path("sample")
    up=st.file_uploader("یا یک فایل FASTA جداگانه انتخاب کن",type=["fasta","fa"],key="seq_extra")
    seq=None
    try:
        if up:
            records=list(SeqIO.parse(StringIO(up.getvalue().decode("utf-8")),"fasta"))
            if not records: raise ValueError("فایل FASTA معتبر نیست.")
            seq=str(records[0].seq).upper()
        elif p:
            seq=fasta_read(p); st.success("فایل ذخیره‌شده استفاده شد: "+p.name)
        else: st.warning("ابتدا فایل DNA نمونه را در بخش بارگذاری ذخیره کن.")
        if seq:
            n=len(seq); gc=(seq.count("G")+seq.count("C"))/n*100
            a,b,c=st.columns(3); a.metric("طول توالی",n); b.metric("محتوای GC",f"{gc:.2f}%"); c.metric("محتوای AT",f"{100-gc:.2f}%")
            counts={x:seq.count(x) for x in "ATGCN"}
            fig=px.bar(x=list(counts),y=list(counts.values()),labels={"x":"باز","y":"تعداد"},title="ترکیب بازهای DNA",
                       color=list(counts),color_discrete_map={"A":"#00d9ff","T":"#ffd700","G":"#ff4d9d","C":"#8be28b","N":"#aaaaaa"})
            fig.update_layout(paper_bgcolor="#050505",plot_bgcolor="#101010",font_color="white")
            st.plotly_chart(fig,use_container_width=True)
            motif=st.text_input("جست‌وجوی موتیف DNA",placeholder="مثلاً ATG")
            if motif: st.metric("تعداد تکرار",seq.count(motif.upper().strip()))
    except Exception as e: st.error(str(e))

# جهش‌ها
elif page=="تحلیل جهش‌ها":
    st.title("🧪 تحلیل جهش‌ها")
    rp,sp=saved_path("reference"),saved_path("sample")
    if not rp or not sp: st.warning("فایل DNA مرجع و نمونه را در بخش بارگذاری ذخیره کن.")
    else:
        st.success("هر دو فایل DNA ذخیره شده‌اند.")
        if st.button("شروع تحلیل جهش‌ها"):
            try:
                result,sim=mutation_compare(fasta_read(rp),fasta_read(sp))
                st.session_state["mut_v8"]=result; st.session_state["sim_v8"]=sim
            except Exception as e: st.error(str(e))
        if "mut_v8" in st.session_state:
            result=st.session_state["mut_v8"]; st.metric("شباهت توالی",f'{st.session_state["sim_v8"]:.2f}%')
            st.metric("تعداد تفاوت‌ها",len(result))
            if result.empty: st.success("تفاوتی پیدا نشد.")
            else:
                st.dataframe(result,use_container_width=True)
                st.download_button("دانلود نتایج جهش",result.to_csv(index=False).encode("utf-8-sig"),"mutation_results.csv","text/csv")

# بیان ژن
elif page=="تحلیل بیان ژن":
    st.title("📊 تحلیل بیان ژن")
    p=saved_path("expression")
    if not p: st.warning("ابتدا ماتریس بیان ژن را در بخش بارگذاری ذخیره کن.")
    else:
        try:
            df=expression_read(p); st.success("فایل ذخیره‌شده: "+p.name)
            st.subheader("پیش‌نمایش"); st.dataframe(df.head(10),use_container_width=True)
            cols=[x for x in df.columns if x!="Gene"]
            control=st.multiselect("نمونه‌های گروه کنترل",cols,key="control_v8")
            patient=st.multiselect("نمونه‌های گروه بیمار",cols,key="patient_v8")
            if st.button("اجرای تحلیل بیان ژن"):
                if len(control)<2 or len(patient)<2: st.error("حداقل دو نمونه برای هر گروه انتخاب کن.")
                elif set(control)&set(patient): st.error("یک نمونه نمی‌تواند در هر دو گروه باشد.")
                else: st.session_state["expr_v8"]=expression_analyze(df,control,patient)
            if "expr_v8" in st.session_state:
                r=st.session_state["expr_v8"]
                if r.empty: st.warning("داده کافی برای تحلیل وجود ندارد.")
                else:
                    x,y,z=st.columns(3)
                    x.metric("افزایش بیان",int((r["وضعیت بیان"]=="افزایش بیان").sum()))
                    y.metric("کاهش بیان",int((r["وضعیت بیان"]=="کاهش بیان").sum()))
                    z.metric("غیرمعنی‌دار",int((r["وضعیت بیان"]=="معنی‌دار نیست").sum()))
                    st.subheader("نتایج تحلیل"); st.dataframe(r,use_container_width=True)
                    plot=r.copy(); plot["منفی لگاریتم P تعدیل‌شده"]=-np.log10(plot["Adjusted P-value"].clip(lower=1e-300))
                    fig=px.scatter(plot,x="Log2 Fold Change",y="منفی لگاریتم P تعدیل‌شده",color="وضعیت بیان",hover_name="Gene",
                        color_discrete_map={"افزایش بیان":"#ff4d9d","کاهش بیان":"#00d9ff","معنی‌دار نیست":"#888888"},title="نمودار ولکانو")
                    fig.add_hline(y=-np.log10(.05),line_dash="dash",line_color="white")
                    fig.add_vline(x=1,line_dash="dash",line_color="#ffd700"); fig.add_vline(x=-1,line_dash="dash",line_color="#ffd700")
                    fig.update_layout(paper_bgcolor="#050505",plot_bgcolor="#101010",font_color="white")
                    st.plotly_chart(fig,use_container_width=True)
                    st.download_button("دانلود نتایج بیان ژن",r.to_csv(index=False).encode("utf-8-sig"),"gene_expression_results.csv","text/csv")
        except Exception as e: st.error("خطا در خواندن یا تحلیل فایل: "+str(e))
    st.warning("این تحلیل اکتشافی است: آزمون t ولچ روی log2(x+1) و اصلاح FDR. برای شمارش خام RNA-seq از DESeq2 یا edgeR استفاده کن.")

# نقشه حرارتی و خوشه‌بندی ژن‌ها
elif page=="نقشه حرارتی و خوشه‌بندی ژن‌ها":
    st.title("🔥 نقشه حرارتی و خوشه‌بندی ژن‌ها")
    st.write("نمایش الگوی بیان ژن‌ها در نمونه‌ها و مرتب‌سازی ژن‌ها/نمونه‌های مشابه با خوشه‌بندی سلسله‌مراتبی.")
    p=saved_path("expression")
    if not p:
        st.warning("ابتدا فایل ماتریس بیان ژن را در بخش بارگذاری و مدیریت فایل‌ها ذخیره کن.")
        st.info("فایل باید یک ستون Gene و چند ستون عددی برای نمونه‌ها داشته باشد؛ برای مثال Control_1 و Disease_1.")
    else:
        try:
            df=expression_read(p)
            sample_cols=[c for c in df.columns if c!="Gene"]
            numeric=df[sample_cols].apply(pd.to_numeric,errors="coerce")
            valid_cols=[c for c in numeric.columns if numeric[c].notna().sum()>=2]
            if len(valid_cols)<2:
                st.error("حداقل دو ستون نمونه با مقادیر عددی لازم است.")
            else:
                data=pd.concat([df[["Gene"]].astype(str),numeric[valid_cols]],axis=1)
                data=data.replace([np.inf,-np.inf],np.nan).dropna(subset=["Gene"])
                mat=data.set_index("Gene").apply(pd.to_numeric,errors="coerce")
                mat=mat.dropna(how="all").fillna(0)
                # ادغام ردیف‌های ژن تکراری با میانگین
                mat=mat.groupby(level=0).mean()
                if mat.shape[0]<2:
                    st.error("برای رسم Heatmap حداقل دو ژن معتبر لازم است.")
                else:
                    st.success(f"ماتریس آماده است: {mat.shape[0]} ژن و {mat.shape[1]} نمونه")
                    transform=st.radio("نوع نمایش مقادیر",["log2(x + 1)","مقدار خام","استانداردسازی Z-score برای هر ژن"],horizontal=True)
                    if (mat<0).any().any() and transform=="log2(x + 1)":
                        st.warning("مقادیر منفی وجود دارد؛ تبدیل log2(x+1) قابل استفاده نیست. مقدار خام یا Z-score را انتخاب کن.")
                        transformed=mat.copy()
                    elif transform=="log2(x + 1)":
                        transformed=np.log2(mat+1)
                    else:
                        transformed=mat.copy()
                    if transform=="استانداردسازی Z-score برای هر ژن":
                        sd=transformed.std(axis=1).replace(0,np.nan)
                        transformed=transformed.sub(transformed.mean(axis=1),axis=0).div(sd,axis=0).fillna(0)
                    max_genes=min(200,transformed.shape[0])
                    n_show=st.slider("حداکثر تعداد ژن‌های نمایش‌داده‌شده",min_value=2,max_value=max_genes,value=min(50,max_genes))
                    if transformed.shape[0]>n_show:
                        variability=transformed.var(axis=1).sort_values(ascending=False)
                        transformed=transformed.loc[variability.head(n_show).index]
                        st.caption("ژن‌های با بیشترین تغییرپذیری برای نمایش انتخاب شده‌اند.")
                    cluster_genes=st.checkbox("خوشه‌بندی ژن‌ها",value=True)
                    cluster_samples=st.checkbox("خوشه‌بندی نمونه‌ها",value=True)
                    shown=transformed.copy()
                    try:
                        if cluster_genes and shown.shape[0]>1:
                            order=leaves_list(linkage(shown.values,method="average",metric="euclidean"))
                            shown=shown.iloc[order]
                        if cluster_samples and shown.shape[1]>1:
                            order=leaves_list(linkage(shown.T.values,method="average",metric="euclidean"))
                            shown=shown.iloc[:,order]
                    except Exception as ce:
                        st.warning("خوشه‌بندی کامل نشد؛ Heatmap بدون ترتیب خوشه‌ای نمایش داده می‌شود. "+str(ce))
                    fig=px.imshow(shown,aspect="auto",color_continuous_scale="RdBu_r",
                                  labels={"x":"نمونه‌ها","y":"ژن‌ها","color":"مقدار بیان"},
                                  title="نقشه حرارتی بیان ژن")
                    fig.update_layout(paper_bgcolor="#050505",plot_bgcolor="#101010",font_color="white",height=max(500,min(1100,shown.shape[0]*18+200)))
                    st.plotly_chart(fig,use_container_width=True)
                    st.subheader("پیش‌نمایش ماتریس نمایش‌داده‌شده")
                    st.dataframe(shown,use_container_width=True)
                    st.download_button("دانلود ماتریس مرتب‌شده CSV",shown.to_csv(encoding="utf-8-sig").encode("utf-8-sig"),"heatmap_clustered_matrix.csv","text/csv")
                    st.caption("نکته علمی: Z-score الگوی نسبی هر ژن را نشان می‌دهد، نه مقدار مطلق بیان. خوشه‌بندی صرفاً بر اساس فاصله عددی انجام می‌شود و به‌تنهایی رابطه زیستی را اثبات نمی‌کند. برای RNA-seq خام، نرمال‌سازی تخصصی پیش از این مرحله ضروری است.")
        except Exception as e:
            st.error("خطا در ساخت Heatmap: "+str(e))

# شبکه ژنی
elif page=="تحلیل شبکه ژنی":
    st.title("🕸️ تحلیل شبکه ژنی")
    p=saved_path("network")
    if not p: st.warning("فایل شبکه ژنی را در بخش بارگذاری ذخیره کن.")
    else:
        try:
            g,r=network_analyze(pd.read_csv(p))
            a,b,c=st.columns(3); a.metric("تعداد ژن‌ها",g.number_of_nodes()); b.metric("تعداد ارتباط‌ها",g.number_of_edges()); c.metric("اجزای متصل",nx.number_connected_components(g))
            st.dataframe(r.sort_values("Degree",ascending=False),use_container_width=True)
            st.download_button("دانلود تحلیل شبکه",r.to_csv(index=False).encode("utf-8-sig"),"network_analysis.csv","text/csv")
        except Exception as e: st.error(str(e))


# غنی‌سازی مسیرهای زیستی GO / KEGG
elif page=="غنی‌سازی مسیرهای زیستی (GO/KEGG)":
    st.title("🧬 غنی‌سازی مسیرهای زیستی (GO / KEGG)")
    st.write("این بخش بررسی می‌کند ژن‌های انتخاب‌شده در کدام فرایندها و مسیرهای زیستی بیش‌ازحد نمایان هستند.")
    st.info("برای اجرای این تحلیل به اینترنت و بسته gseapy نیاز است. نام ژن‌ها باید با شناسه‌های پایگاه انتخاب‌شده سازگار باشند؛ معمولاً نمادهای ژنی انسانی مانند TP53 یا EGFR.")
    source=st.radio("منبع فهرست ژن‌ها",["ورود دستی ژن‌ها","استفاده از فایل بیان ژن","استفاده از فایل شبکه ژنی"],horizontal=True)
    genes=[]
    if source=="ورود دستی ژن‌ها":
        raw=st.text_area("ژن‌ها را وارد کن (با کاما، فاصله یا خط جدید جدا کن)",height=130,placeholder="TP53, EGFR, BRCA1, MYC")
        import re
        genes=[x.strip() for x in re.split(r"[,;\s]+",raw) if x.strip()]
    elif source=="استفاده از فایل بیان ژن":
        ep=saved_path("expression")
        if ep:
            try:
                edf=expression_read(ep)
                genes=edf["Gene"].dropna().astype(str).str.strip().tolist()
                st.success(f"{len(set(genes))} ژن از فایل بیان ژن خوانده شد.")
            except Exception as e: st.error("خواندن فایل بیان ژن ناموفق بود: "+str(e))
        else: st.warning("ابتدا فایل بیان ژن را در بخش بارگذاری ذخیره کن.")
    else:
        npth=saved_path("network")
        if npth:
            try:
                ndf=pd.read_csv(npth)
                if not {"source","target"}.issubset(ndf.columns): raise ValueError("ستون‌های source و target لازم هستند.")
                genes=pd.concat([ndf["source"],ndf["target"]]).dropna().astype(str).str.strip().tolist()
                st.success(f"{len(set(genes))} ژن یکتا از فایل شبکه خوانده شد.")
            except Exception as e: st.error("خواندن فایل شبکه ناموفق بود: "+str(e))
        else: st.warning("ابتدا فایل شبکه ژنی را در بخش بارگذاری ذخیره کن.")
    genes=list(dict.fromkeys([g for g in genes if g and g.lower()!="nan"]))
    if genes:
        st.metric("تعداد ژن‌های یکتا",len(genes))
        with st.expander("مشاهده فهرست ژن‌ها"):
            st.write(", ".join(genes))
    libraries=st.multiselect("پایگاه‌های مورد بررسی",
        ["GO_Biological_Process_2023","GO_Molecular_Function_2023","GO_Cellular_Component_2023","KEGG_2021_Human"],
        default=["GO_Biological_Process_2023","KEGG_2021_Human"],
        format_func=lambda x: {"GO_Biological_Process_2023":"GO — فرایندهای زیستی (2023)","GO_Molecular_Function_2023":"GO — عملکرد مولکولی (2023)","GO_Cellular_Component_2023":"GO — اجزای سلولی (2023)","KEGG_2021_Human":"KEGG — انسان (2021)"}.get(x,x))
    cutoff=st.slider("حد آستانه P-value تعدیل‌شده",min_value=0.001,max_value=0.20,value=0.05,step=0.001,format="%.3f")
    if st.button("اجرای غنی‌سازی مسیرها",type="primary"):
        if len(genes)<2: st.error("حداقل دو ژن وارد کن.")
        elif not libraries: st.error("حداقل یک پایگاه انتخاب کن.")
        else:
            try:
                import gseapy as gp
                combined=[]
                progress=st.progress(0)
                status=st.empty()
                for i,lib in enumerate(libraries):
                    status.write("در حال بررسی: "+lib+" | گونه: انسان")
                    # Enrichr در این فراخوانی مقدار lowercase را انتظار دارد.
                    enr=gp.enrichr(gene_list=genes,gene_sets=lib,organism="human",outdir=None,cutoff=1.0)
                    if enr.results is not None and not enr.results.empty:
                        tmp=enr.results.copy(); tmp["پایگاه"]=lib; combined.append(tmp)
                    progress.progress((i+1)/len(libraries))
                status.empty(); progress.empty()
                if combined:
                    result=pd.concat(combined,ignore_index=True)
                    adjcol="Adjusted P-value" if "Adjusted P-value" in result.columns else None
                    if adjcol:
                        result[adjcol]=pd.to_numeric(result[adjcol],errors="coerce")
                        shown=result[result[adjcol]<=cutoff].sort_values(adjcol)
                    else: shown=result
                    st.session_state["pathway_v9_all"]=result
                    st.session_state["pathway_v9_shown"]=shown
                    st.success(f"تحلیل تمام شد؛ {len(shown)} مسیر با آستانه انتخابی پیدا شد.")
                else:
                    st.warning("برای این ژن‌ها نتیجه‌ای از پایگاه‌ها دریافت نشد. نماد ژن‌ها، گونه و اتصال اینترنت را بررسی کن.")
            except ImportError:
                st.error("بسته gseapy نصب نیست. در ترمینال VS Code دستور نصب نسخه ۹ را اجرا کن.")
            except Exception as e:
                st.error("اجرای تحلیل ناموفق بود. اتصال اینترنت، نام ژن‌ها و دسترسی به سرویس Enrichr را بررسی کن. جزئیات: "+str(e))
    if "pathway_v9_shown" in st.session_state:
        result=st.session_state["pathway_v9_shown"]
        if result.empty: st.warning("مسیر معناداری با آستانه انتخاب‌شده پیدا نشد. می‌توانی آستانه را تغییر بدهی و دوباره اجرا کنی.")
        else:
            st.subheader("نتایج مسیرهای زیستی")
            cols=[c for c in ["پایگاه","Term","Overlap","P-value","Adjusted P-value","Genes"] if c in result.columns]
            st.dataframe(result[cols].sort_values("Adjusted P-value") if "Adjusted P-value" in cols else result[cols],use_container_width=True)
            if "Adjusted P-value" in result.columns and "Term" in result.columns:
                chart=result.copy(); chart["-log10(FDR)"]=-np.log10(pd.to_numeric(chart["Adjusted P-value"],errors="coerce").clip(lower=1e-300))
                chart=chart.sort_values("-log10(FDR)",ascending=False).head(20)
                fig=px.bar(chart,x="-log10(FDR)",y="Term",color="پایگاه" if "پایگاه" in chart.columns else None,orientation="h",title="۲۰ مسیر برتر بر اساس FDR")
                fig.update_layout(paper_bgcolor="#050505",plot_bgcolor="#101010",font_color="white",yaxis={"categoryorder":"total ascending"})
                st.plotly_chart(fig,use_container_width=True)
            st.download_button("دانلود نتایج غنی‌سازی (CSV)",result.to_csv(index=False).encode("utf-8-sig"),"pathway_enrichment_results.csv","text/csv")
    st.warning("تفسیر: غنی‌سازی آماری به معنی اثبات فعال بودن مسیر نیست. نتیجه به فهرست ژن‌ها، گونه، پایگاه انتخابی و مجموعه ژن‌های پس‌زمینه وابسته است. برای تحلیل دقیق‌تر، مجموعه ژن‌های پس‌زمینه و شناسه‌های استاندارد را مشخص کن.")

# شبکه سه‌بعدی
elif page=="گزارش‌گیری PDF و Excel":
    st.title("📑 گزارش‌گیری حرفه‌ای PDF و Excel")
    st.write("خروجی‌های موجود در حافظه برنامه و فایل‌های ذخیره‌شده را در یک بسته گزارش جمع‌آوری کن.")
    if st.button("ساخت گزارش Excel", type="primary"):
        try:
            from openpyxl import Workbook
            from openpyxl.styles import Font, PatternFill, Alignment
            from openpyxl.utils import get_column_letter
            output=BytesIO(); wb=Workbook(); ws=wb.active; ws.title="Summary"
            ws.append(["Gene Analysis Report"]); ws.append(["Generated by Gene Network Analysis"])
            ws.append(["Data file", "Available"])
            for k,label in [("reference","Reference DNA"),("sample","Sample DNA"),("network","Gene network"),("expression","Expression matrix")]:
                ws.append([label, "Yes" if saved_path(k) else "No"])
            for sh in wb.worksheets:
                for cell in sh[1]: cell.font=Font(bold=True,color="FFFFFF",size=14); cell.fill=PatternFill("solid",fgColor="111111")
            def add_sheet(name, frame):
                if frame is None or not isinstance(frame,pd.DataFrame) or frame.empty: return
                sh=wb.create_sheet(name[:31]); sh.append([str(c) for c in frame.columns])
                for row in frame.replace([np.inf,-np.inf],np.nan).itertuples(index=False,name=None):
                    sh.append([None if pd.isna(v) else (v.item() if isinstance(v,np.generic) else v) for v in row])
                for cell in sh[1]: cell.font=Font(bold=True,color="FFFFFF"); cell.fill=PatternFill("solid",fgColor="12343B")
                sh.freeze_panes="A2"; sh.auto_filter.ref=sh.dimensions
                for col in sh.columns:
                    letter=get_column_letter(col[0].column); width=min(38,max(12,max(len(str(c.value or "")) for c in list(col)[:200])+2)); sh.column_dimensions[letter].width=width
            if saved_path("expression"):
                add_sheet("Expression matrix",expression_read(saved_path("expression")))
            if saved_path("network"):
                ng,nr=network_analyze(pd.read_csv(saved_path("network"))); add_sheet("Network metrics",nr)
            for key,name in [("expr_v8","Expression results"),("mut_v8","Mutation results"),("pathway_v9_all","Pathway results"),("modules_v12","Network modules")]:
                add_sheet(name,st.session_state.get(key))
            wb.save(output); output.seek(0)
            st.download_button("دانلود گزارش Excel",output.getvalue(),"gene_analysis_report.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
            st.success("گزارش Excel آماده شد.")
        except Exception as e: st.error("ساخت Excel ناموفق بود: "+str(e))
    st.markdown("---")
    st.subheader("گزارش PDF")
    st.caption("گزارش PDF خلاصه انگلیسی و جداول نتایج را تولید می‌کند؛ برای نمایش بی‌نقص حروف فارسی در PDF به فونت فارسی و موتور شکل‌دهی متن نیاز است.")
    if st.button("ساخت گزارش PDF"):
        try:
            from reportlab.lib.pagesizes import A4
            from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
            from reportlab.lib import colors
            from reportlab.lib.styles import getSampleStyleSheet
            from reportlab.lib.units import mm
            out=BytesIO(); doc=SimpleDocTemplate(out,pagesize=A4,rightMargin=15*mm,leftMargin=15*mm,topMargin=15*mm,bottomMargin=15*mm)
            styles=getSampleStyleSheet(); story=[Paragraph("Gene Analysis Report",styles["Title"]),Paragraph("Summary of available analysis results",styles["Normal"]),Spacer(1,10)]
            summary=[["Data source","Status"]]+[[x,"Available" if saved_path(k) else "Not available"] for k,x in [("reference","Reference DNA"),("sample","Sample DNA"),("network","Gene network"),("expression","Expression matrix")]]
            t=Table(summary,repeatRows=1); t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#12343b")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("GRID",(0,0),(-1,-1),.4,colors.grey),("PADDING",(0,0),(-1,-1),6)])); story += [t,Spacer(1,12)]
            for key,label in [("expr_v8","Gene expression results"),("mut_v8","Mutation results"),("pathway_v9_shown","Pathway enrichment results"),("modules_v12","Network modules")]:
                frame=st.session_state.get(key)
                if isinstance(frame,pd.DataFrame) and not frame.empty:
                    story.append(Paragraph(label,styles["Heading2"]))
                    small=frame.head(25).copy(); data=[[str(c) for c in small.columns[:6]]]
                    for row in small.iloc[:,:6].itertuples(index=False,name=None): data.append([str(v)[:45] for v in row])
                    tb=Table(data,repeatRows=1); tb.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#12343b")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("GRID",(0,0),(-1,-1),.3,colors.grey),("FONTSIZE",(0,0),(-1,-1),7),("PADDING",(0,0),(-1,-1),4)])); story.extend([tb,Spacer(1,8)])
            doc.build(story); out.seek(0)
            st.download_button("دانلود گزارش PDF",out.getvalue(),"gene_analysis_report.pdf","application/pdf")
        except Exception as e: st.error("ساخت PDF ناموفق بود. مطمئن شو reportlab نصب است. جزئیات: "+str(e))
    st.info("گزارش فقط نتایجی را شامل می‌شود که در همین نشست تحلیل شده‌اند؛ ماتریس بیان ژن و شاخص‌های شبکه نیز از فایل‌های ذخیره‌شده اضافه می‌شوند.")

# ماژول‌ها و خوشه‌های شبکه ژنی
elif page=="ماژول‌ها و خوشه‌های شبکه ژنی":
    st.title("🧩 شناسایی ماژول‌ها و خوشه‌های شبکه ژنی")
    st.write("گروه‌بندی ژن‌ها بر اساس ارتباطات موجود در فایل شبکه و شناسایی گره‌های مرکزی هر گروه.")
    p=saved_path("network")
    if not p:
        st.warning("ابتدا فایل شبکه ژنی را در بخش بارگذاری ذخیره کن؛ فایل باید ستون‌های source و target داشته باشد.")
    else:
        try:
            graph,_=network_analyze(pd.read_csv(p))
            if graph.number_of_edges()==0: st.warning("شبکه برای شناسایی ماژول‌ها باید حداقل یک ارتباط داشته باشد.")
            else:
                resolution=st.slider("میزان تفکیک ماژول‌ها",0.5,2.0,1.0,0.1)
                communities=list(nx.algorithms.community.greedy_modularity_communities(graph))
                # شبکه ساده و بدون وزن؛ resolution از الگوریتم Louvain در صورت موجود بودن استفاده می‌شود.
                try:
                    communities=list(nx.algorithms.community.louvain_communities(graph,resolution=resolution,seed=42))
                except Exception:
                    pass
                communities=sorted(communities,key=len,reverse=True)
                rows=[]; module_of={}
                for i,community in enumerate(communities,1):
                    sub=graph.subgraph(community); degree=dict(sub.degree())
                    hubs=sorted(degree,key=degree.get,reverse=True)[:5]
                    for gene in community: module_of[gene]=i
                    rows.append({"Module":f"M{i}","تعداد ژن‌ها":len(community),"تعداد ارتباطات داخلی":sub.number_of_edges(),"ژن‌های مرکزی":", ".join(hubs),"فهرست ژن‌ها":", ".join(sorted(map(str,community)))})
                result=pd.DataFrame(rows); st.session_state["modules_v12"]=result
                a,b,c=st.columns(3); a.metric("تعداد ماژول‌ها",len(communities)); b.metric("تعداد ژن‌ها",graph.number_of_nodes()); c.metric("تعداد ارتباط‌ها",graph.number_of_edges())
                st.subheader("خلاصه ماژول‌ها"); st.dataframe(result,use_container_width=True)
                colorscale=px.colors.qualitative.Plotly
                pos=nx.spring_layout(graph,seed=42)
                ex=[]; ey=[]
                for u,v in graph.edges(): ex.extend([pos[u][0],pos[v][0],None]); ey.extend([pos[u][1],pos[v][1],None])
                edge_trace=go.Scatter(x=ex,y=ey,mode="lines",line=dict(color="#555",width=1),hoverinfo="none")
                node_trace=go.Scatter(x=[pos[n][0] for n in graph.nodes()],y=[pos[n][1] for n in graph.nodes()],mode="markers+text",text=[str(n) for n in graph.nodes()],textposition="top center",marker=dict(size=12,color=[colorscale[(module_of[n]-1)%len(colorscale)] for n in graph.nodes()],line=dict(color="white",width=1)),hovertext=[f"{n} | Module M{module_of[n]}" for n in graph.nodes()],hoverinfo="text")
                fig=go.Figure([edge_trace,node_trace]); fig.update_layout(title="Gene network modules",paper_bgcolor="#050505",plot_bgcolor="#101010",font_color="white",height=650,showlegend=False)
                st.plotly_chart(fig,use_container_width=True)
                st.download_button("دانلود فهرست ماژول‌ها CSV",result.to_csv(index=False).encode("utf-8-sig"),"gene_network_modules.csv","text/csv")
                st.caption("ماژول‌ها بر اساس ساختار ارتباطی فایل ورودی شناسایی می‌شوند؛ این گروه‌بندی به‌تنهایی تعامل فیزیکی یا رابطه علّی زیستی را اثبات نمی‌کند.")
        except Exception as e: st.error("تحلیل ماژول‌ها ناموفق بود: "+str(e))

elif page=="نمایش سه‌بعدی شبکه ژنی":
    st.title("🌐 نمایش تعاملی سه‌بعدی شبکه ژنی")
    p=saved_path("network")
    if not p:
        st.warning("ابتدا فایل شبکه ژنی را در بخش بارگذاری ذخیره کن.")
    else:
        try:
            g,_=network_analyze(pd.read_csv(p))
            if g.number_of_nodes() == 0:
                st.warning("شبکه خالی است.")
            else:
                nodes_all=list(g.nodes())
                deg=dict(g.degree())
                c1,c2,c3=st.columns(3)
                min_degree=c1.slider("حداقل درجه برای نمایش",0,max(1,max(deg.values())),0)
                label_mode=c2.selectbox("نمایش برچسب ژن‌ها",["همه ژن‌ها","بدون برچسب"])
                color_mode=c3.selectbox("رنگ‌بندی گره‌ها",["درجه ارتباط","ماژول شبکه"])
                search_gene=st.text_input("جست‌وجوی ژن در شبکه",placeholder="نام یا شناسه ژن")
                keep=[n for n in nodes_all if deg[n]>=min_degree]
                if search_gene.strip():
                    keep=[n for n in keep if search_gene.strip().lower() in str(n).lower()]
                sg=g.subgraph(keep).copy()
                if sg.number_of_nodes()==0:
                    st.warning("با فیلترهای انتخابی ژنی برای نمایش باقی نمانده است.")
                else:
                    communities=list(nx.algorithms.community.greedy_modularity_communities(g)) if g.number_of_edges() else [{n} for n in g.nodes()]
                    module_of={}
                    for mi,community in enumerate(communities,1):
                        for gene in community: module_of[gene]=mi
                    pos=nx.spring_layout(sg,dim=3,seed=42)
                    ex=[];ey=[];ez=[]
                    for u,v in sg.edges():
                        ex.extend([pos[u][0],pos[v][0],None])
                        ey.extend([pos[u][1],pos[v][1],None])
                        ez.extend([pos[u][2],pos[v][2],None])
                    edge_trace=go.Scatter3d(x=ex,y=ey,z=ez,mode="lines",
                        line=dict(color="#666666",width=2),hoverinfo="none",name="ارتباط")
                    palette=px.colors.qualitative.Bold
                    if color_mode=="درجه ارتباط":
                        node_colors=[deg[n] for n in sg.nodes()]
                        marker_colorbar=dict(title="Degree")
                    else:
                        node_colors=[palette[(module_of.get(n,1)-1)%len(palette)] for n in sg.nodes()]
                        marker_colorbar=None
                    labels=[str(n) if label_mode=="همه ژن‌ها" else "" for n in sg.nodes()]
                    hover=[f"ژن: {n}<br>Degree: {deg[n]}<br>ماژول: M{module_of.get(n,'?')}" for n in sg.nodes()]
                    marker=dict(size=8,color=node_colors,colorscale="Turbo" if color_mode=="درجه ارتباط" else None,
                                showscale=color_mode=="درجه ارتباط",line=dict(color="white",width=0.7))
                    points=go.Scatter3d(x=[pos[n][0] for n in sg.nodes()],
                        y=[pos[n][1] for n in sg.nodes()],z=[pos[n][2] for n in sg.nodes()],
                        mode="markers+text" if label_mode=="همه ژن‌ها" else "markers",
                        text=labels,textposition="top center",hovertext=hover,hoverinfo="text",
                        marker=marker,name="ژن‌ها")
                    fig=go.Figure([edge_trace,points])
                    fig.update_layout(paper_bgcolor="#050505",plot_bgcolor="#050505",font_color="white",
                        height=760,margin=dict(l=0,r=0,t=35,b=0),
                        scene=dict(bgcolor="#050505",xaxis=dict(visible=False),yaxis=dict(visible=False),zaxis=dict(visible=False)),
                        legend=dict(font=dict(color="white")))
                    st.plotly_chart(fig,use_container_width=True)
                    st.metric("ژن‌های قابل مشاهده",sg.number_of_nodes())
                    st.caption("برای شبکه‌های بزرگ، فیلتر حداقل درجه و جست‌وجو را به‌کار ببر. چیدمان سه‌بعدی صرفاً نمایش ساختار فایل ورودی است؛ به‌تنهایی تعامل فیزیکی یا رابطه علّی را اثبات نمی‌کند.")
                    table=pd.DataFrame({"Gene":list(sg.nodes()),"Degree":[deg[n] for n in sg.nodes()],
                                        "Module":[f"M{module_of.get(n,'?')}" for n in sg.nodes()]})
                    st.dataframe(table.sort_values("Degree",ascending=False),use_container_width=True)
                    st.download_button("دانلود ژن‌های نمایش‌داده‌شده CSV",table.to_csv(index=False).encode("utf-8-sig"),
                                       "network_3d_visible_genes.csv","text/csv")
        except Exception as e:
            st.error("ساخت شبکه سه‌بعدی ناموفق بود: "+str(e))

# DNA سه‌بعدی
elif page=="نمایش سه‌بعدی DNA":
    st.title("🧬 نمایش سه‌بعدی DNA بر اساس توالی واقعی")
    structure_path=saved_path("structure")
    if structure_path:
        st.info("فایل PDB ذخیره‌شده شناسایی شد؛ می‌توانی ساختار مولکولی را نمایش بدهی.")
        view=st.radio("نوع نمایش",["ساختار مولکولی PDB","مدل مارپیچ بر اساس FASTA"],horizontal=True)
    else:
        view="مدل مارپیچ بر اساس FASTA"

    if view=="ساختار مولکولی PDB":
        try:
            xyz,elements,atom_names=pdb_atoms(structure_path)
            element_colors={"C":"#b0b0b0","N":"#2878ff","O":"#ff3333","S":"#e6d300","P":"#ff9900","H":"#eeeeee"}
            colors=[element_colors.get(e,"#bb66ff") for e in elements]
            fig=go.Figure(go.Scatter3d(x=xyz[:,0],y=xyz[:,1],z=xyz[:,2],mode="markers",
                marker=dict(size=3,color=colors),text=atom_names,hoverinfo="text"))
            fig.update_layout(paper_bgcolor="#050505",font_color="white",height=750,
                scene=dict(bgcolor="#050505",xaxis_title="X (Å)",yaxis_title="Y (Å)",zaxis_title="Z (Å)"))
            st.plotly_chart(fig,use_container_width=True)
            st.caption("این نمایش از مختصات اتمی موجود در فایل PDB استفاده می‌کند. اتم‌ها در صورت بزرگ بودن فایل برای روان‌تر شدن نمایش نمونه‌برداری می‌شوند.")
        except Exception as e:
            st.error("خواندن فایل PDB ناموفق بود: "+str(e))
    else:
        seq_path=saved_path("sample")
        if not seq_path:
            st.warning("برای ساخت مدل وابسته به توالی، ابتدا فایل DNA نمونه را در قالب FASTA ذخیره کن.")
        else:
            try:
                seq=fasta_read(seq_path)
                st.success(f"توالی بارگذاری‌شده: {len(seq):,} باز")
                max_show=min(500,len(seq))
                n_show=st.slider("تعداد بازهای قابل نمایش از ابتدای توالی",min_value=min(10,max_show),
                                 max_value=max_show,value=min(120,max_show),step=1)
                seq_view=seq[:n_show]
                radius=1.0
                turns_per_base=2*np.pi/10.5
                idx=np.arange(n_show)
                theta=idx*turns_per_base
                z=idx*0.34
                x1=radius*np.cos(theta); y1=radius*np.sin(theta)
                x2=radius*np.cos(theta+np.pi); y2=radius*np.sin(theta+np.pi)
                base_colors={"A":"#00d9ff","T":"#ffd700","G":"#ff4d9d","C":"#8be28b","N":"#aaaaaa"}
                fig=go.Figure()
                # دو ستون قندی-فسفاتی شماتیک
                fig.add_trace(go.Scatter3d(x=x1,y=y1,z=z,mode="lines",line=dict(color="#00bcd4",width=7),name="ستون اول"))
                fig.add_trace(go.Scatter3d(x=x2,y=y2,z=z,mode="lines",line=dict(color="#ff4d9d",width=7),name="ستون دوم"))
                # نردبان جفت‌بازها؛ بازهای مکمل با رنگ مجزا و موقعیت
                for i,base in enumerate(seq_view):
                    partner={"A":"T","T":"A","G":"C","C":"G"}.get(base,"N")
                    fig.add_trace(go.Scatter3d(x=[x1[i],x2[i]],y=[y1[i],y2[i]],z=[z[i],z[i]],
                        mode="lines+markers",line=dict(color="#777777",width=2),
                        marker=dict(size=3,color=[base_colors[base],base_colors[partner]]),
                        showlegend=False,hoverinfo="skip"))
                fig.add_trace(go.Scatter3d(x=x1,y=y1,z=z,mode="markers",
                    marker=dict(size=4,color=[base_colors[b] for b in seq_view]),
                    text=[f"موقعیت {i+1}: {b}" for i,b in enumerate(seq_view)],hoverinfo="text",name="بازهای رشته اول"))
                fig.add_trace(go.Scatter3d(x=x2,y=y2,z=z,mode="markers",
                    marker=dict(size=4,color=[base_colors[{"A":"T","T":"A","G":"C","C":"G"}.get(b,"N")] for b in seq_view]),
                    text=[f"موقعیت {i+1}: { {'A':'T','T':'A','G':'C','C':'G'}.get(b,'N') }" for i,b in enumerate(seq_view)],
                    hoverinfo="text",name="بازهای مکمل"))
                fig.update_layout(paper_bgcolor="#050505",font_color="white",height=760,
                    margin=dict(l=0,r=0,t=35,b=0),
                    scene=dict(bgcolor="#050505",xaxis=dict(visible=False),yaxis=dict(visible=False),
                               zaxis_title="موقعیت در امتداد DNA",aspectmode="data"))
                st.plotly_chart(fig,use_container_width=True)
                st.markdown("**راهنمای رنگ بازها:** A آبی فیروزه‌ای | T زرد | G صورتی | C سبز | N خاکستری")
                selected=st.number_input("مشاهده جزئیات یک موقعیت",min_value=1,max_value=n_show,value=1,step=1)
                base=seq_view[int(selected)-1]
                complement={"A":"T","T":"A","G":"C","C":"G"}.get(base,"نامشخص")
                a,b,c=st.columns(3)
                a.metric("موقعیت",int(selected)); b.metric("باز در توالی",base); c.metric("باز مکمل",complement)
                st.code(seq_view,language=None)
                st.caption("این مدل هندسی از توالی FASTA ساخته شده و برای نمایش ترتیب بازها و مکمل‌بودن آن‌هاست؛ مختصات اتمی واقعی نیست. برای ساختار مولکولی واقعی، فایل PDB معتبر لازم است.")
            except Exception as e:
                st.error("ساخت مدل DNA ناموفق بود: "+str(e))

elif page=="شناسنامه و اطلاعات ژن‌ها":
    st.title("🧬 شناسنامه و اطلاعات ژن‌ها")
    ann_path=saved_path("annotation")
    net_path=saved_path("network")
    exp_path=saved_path("expression")
    ann=None
    if ann_path:
        try:
            ann=parse_annotation(ann_path)
            st.success(f"حاشیه‌نویسی خوانده شد: {len(ann)} ردیف ژنی/رونوشت")
        except Exception as e:
            st.error("خواندن حاشیه‌نویسی ناموفق بود: "+str(e))
    else:
        st.info("برای نمایش موقعیت کروموزومی، طول ژن و رشته، فایل GFF3/GTF را در بخش بارگذاری اضافه کن.")
    network_genes=[]
    if net_path:
        try:
            ng=pd.read_csv(net_path)
            if {"source","target"}.issubset(ng.columns):
                network_genes=sorted(set(ng["source"].dropna().astype(str))|set(ng["target"].dropna().astype(str)))
        except Exception:
            pass
    expression_df=None
    if exp_path:
        try:
            expression_df=expression_read(exp_path)
        except Exception:
            pass
    options=set(network_genes)
    if ann is not None:
        options.update(ann["Gene"].dropna().astype(str))
        options.update(ann["Gene ID"].dropna().astype(str))
    if expression_df is not None:
        options.update(expression_df["Gene"].dropna().astype(str))
    options=sorted(options)
    if not options:
        st.warning("هنوز فهرست ژنی قابل استفاده‌ای وجود ندارد. فایل شبکه، بیان ژن یا GFF3/GTF را بارگذاری کن.")
    else:
        selected_gene=st.selectbox("انتخاب ژن",options)
        st.subheader("اطلاعات شناسایی")
        st.write(f"**ژن انتخاب‌شده:** {selected_gene}")
        if ann is not None:
            matched=gene_annotation_for_name(ann,selected_gene)
            if not matched.empty:
                st.dataframe(matched,use_container_width=True)
            else:
                st.caption("برای این شناسه در فایل حاشیه‌نویسی تطبیق مستقیمی پیدا نشد.")
        if net_path:
            try:
                graph,_=network_analyze(pd.read_csv(net_path))
                if selected_gene in graph:
                    degree=graph.degree(selected_gene)
                    neighbors=sorted(map(str,graph.neighbors(selected_gene)))
                    a,b=st.columns(2)
                    a.metric("Degree",degree)
                    b.metric("تعداد همسایه‌ها",len(neighbors))
                    st.write("**ژن‌های متصل:**")
                    st.write(", ".join(neighbors) if neighbors else "ارتباطی ثبت نشده است.")
                else:
                    st.caption("این ژن در فایل شبکه ثبت نشده است.")
            except Exception as e:
                st.warning("شاخص شبکه در دسترس نیست: "+str(e))
        if expression_df is not None:
            rows=expression_df[expression_df["Gene"].astype(str).str.upper()==selected_gene.upper()]
            if not rows.empty:
                st.write("**مقادیر بیان ثبت‌شده در فایل:**")
                st.dataframe(rows,use_container_width=True)
            else:
                st.caption("برای این ژن ردیفی در ماتریس بیان پیدا نشد.")
    st.caption("محتوای این شناسنامه فقط از فایل‌های بارگذاری‌شده استخراج می‌شود. اگر annotation یا داده عملکردی موجود نباشد، اطلاعات آن حدس زده نمی‌شود.")



elif page=="مدیریت نتایج ذخیره‌شده":
    st.title("💾 مدیریت و بازیابی نتایج تحلیل")
    results_dir=STORE/"analysis_results"
    results_dir.mkdir(exist_ok=True)
    result_keys={
        "expr_v8":("نتایج بیان ژن","expression_results.csv"),
        "mut_v8":("نتایج جهش","mutation_results.csv"),
        "pathway_v9_all":("نتایج غنی‌سازی مسیرها","pathway_results.csv"),
        "modules_v12":("ماژول‌های شبکه ژنی","network_modules.csv")
    }
    st.write("نتایج موجود در نشست فعلی را در پوشه saved_data ذخیره کن تا پس از بستن برنامه هم باقی بمانند.")
    if st.button("ذخیره همه نتایج موجود در این نشست",type="primary"):
        saved_count=0
        for key,(label,filename) in result_keys.items():
            frame=st.session_state.get(key)
            if isinstance(frame,pd.DataFrame) and not frame.empty:
                frame.to_csv(results_dir/filename,index=False,encoding="utf-8-sig")
                saved_count+=1
        metadata={"similarity_percent":st.session_state.get("sim_v8")}
        (results_dir/"analysis_metadata.json").write_text(
            json.dumps(metadata,ensure_ascii=False,indent=2,default=str),encoding="utf-8")
        if saved_count:
            st.success(f"{saved_count} مجموعه نتیجه ذخیره شد.")
        else:
            st.warning("در نشست فعلی نتیجه‌ای برای ذخیره وجود ندارد. ابتدا یک تحلیل اجرا کن.")
    st.markdown("---")
    st.subheader("نتایج ذخیره‌شده روی رایانه")
    files=sorted(results_dir.glob("*.csv"))
    if not files:
        st.info("هنوز نتیجه‌ای ذخیره نشده است.")
    else:
        selected_file=st.selectbox("انتخاب نتیجه برای بازیابی",files,format_func=lambda x:x.name)
        try:
            loaded=pd.read_csv(selected_file)
            st.dataframe(loaded,use_container_width=True)
            st.download_button("دانلود نسخه CSV",loaded.to_csv(index=False).encode("utf-8-sig"),
                               selected_file.name,"text/csv")
            reverse_keys={filename:key for key,(_,filename) in result_keys.items()}
            restore_key=reverse_keys.get(selected_file.name)
            if restore_key and st.button("بازیابی در نشست فعلی"):
                st.session_state[restore_key]=loaded
                st.success("نتیجه در نشست فعلی بازیابی شد.")
            if st.button("حذف این نتیجه ذخیره‌شده"):
                selected_file.unlink(missing_ok=True)
                st.success("فایل نتیجه حذف شد.")
                st.rerun()
        except Exception as e:
            st.error("خواندن نتیجه ذخیره‌شده ناموفق بود: "+str(e))
    st.caption("این بخش خروجی‌های جدولی تحلیل‌های اجراشده در نشست را ذخیره می‌کند. فایل‌های ورودی همچنان جداگانه در پوشه saved_data نگهداری می‌شوند.")


# مرحله ۱۷: تحلیل اثر احتمالی جهش‌ها
elif page=="تحلیل اثر احتمالی جهش‌ها":
    st.title("🧬 مرحله ۱۷ — تحلیل اثر احتمالی جهش‌ها")
    st.write("این بخش تغییرات DNA را با ترجمه کدون‌ها بررسی می‌کند. برای تفسیر پروتئینی معتبر، توالی باید ناحیه کدکننده (CDS) کامل، در جهت درست و در چارچوب خوانش صحیح باشد.")
    rp,sp=saved_path("reference"),saved_path("sample")
    if not rp or not sp:
        st.warning("ابتدا فایل DNA مرجع و DNA نمونه را در بخش بارگذاری ذخیره کن.")
    else:
        try:
            from Bio.Seq import Seq
            ref_seq=fasta_read(rp)
            sample_seq=fasta_read(sp)
            st.caption(f"طول مرجع: {len(ref_seq):,} باز | طول نمونه: {len(sample_seq):,} باز")
            coding_assumption=st.checkbox("فرض می‌کنم توالی واردشده یک CDS کامل است که از اولین باز، در جهت 5′ به 3′ و در چارچوب صحیح شروع می‌شود.",value=False)
            if st.button("اجرای تحلیل اثر جهش‌ها",type="primary"):
                variants,similarity=mutation_compare(ref_seq,sample_seq)
                st.session_state["effect17_variants"]=variants
                st.session_state["effect17_similarity"]=similarity
                st.session_state["effect17_coding_assumption"]=coding_assumption
                effects=[]
                has_indel=bool((variants["نوع تغییر"].isin(["درج","حذف"])).any()) if not variants.empty else False
                net_indel=0
                if not variants.empty:
                    net_indel=int((variants["نوع تغییر"]=="درج").sum())-int((variants["نوع تغییر"]=="حذف").sum())
                for _,v in variants.iterrows():
                    typ=v["نوع تغییر"]
                    effect="اثر پروتئینی قابل تعیین نیست"
                    ref_codon=sample_codon=ref_aa=sample_aa="—"
                    if typ in ("درج","حذف"):
                        effect="تغییر طول توالی؛ نیازمند بررسی چارچوب خوانش"
                        if abs(net_indel)%3:
                            effect="احتمال تغییر چارچوب خوانش (frameshift)؛ وابسته به محل CDS"
                        else:
                            effect="درج/حذف مضرب ۳؛ احتمال تغییر تعداد اسیدهای آمینه بدون frameshift"
                    elif typ=="جایگزینی (SNP)" and coding_assumption and not has_indel:
                        pos=int(v["موقعیت مرجع"])-1
                        codon_start=(pos//3)*3
                        ref_codon=ref_seq[codon_start:codon_start+3]
                        sample_codon=sample_seq[codon_start:codon_start+3]
                        if len(ref_codon)==3 and len(sample_codon)==3 and all(x in "ATGC" for x in ref_codon+sample_codon):
                            ref_aa=str(Seq(ref_codon).translate())
                            sample_aa=str(Seq(sample_codon).translate())
                            if ref_aa==sample_aa:
                                effect="مترادف (synonymous): اسیدآمینه تغییر نکرده"
                            elif sample_aa=="*":
                                effect="ایجاد کدون توقف (stop-gained)"
                            elif ref_aa=="*":
                                effect="حذف کدون توقف (stop-lost)"
                            else:
                                effect="تغییر اسیدآمینه (missense)"
                        else:
                            effect="کدون ناقص یا دارای باز مبهم؛ ترجمه انجام نشد"
                    elif typ=="جایگزینی (SNP)" and not coding_assumption:
                        effect="SNP شناسایی شد؛ برای تعیین اثر پروتئینی، CDS و چارچوب خوانش لازم است"
                    effects.append({**v.to_dict(),"کدون مرجع":ref_codon,"کدون نمونه":sample_codon,
                                    "اسیدآمینه مرجع":ref_aa,"اسیدآمینه نمونه":sample_aa,"اثر احتمالی":effect})
                st.session_state["effect17_results"]=pd.DataFrame(effects)
            if "effect17_results" in st.session_state:
                res=st.session_state["effect17_results"]
                sim=st.session_state.get("effect17_similarity")
                if sim is not None:
                    a,b,c=st.columns(3)
                    a.metric("شباهت توالی",f"{sim:.2f}%")
                    b.metric("تعداد تغییرات",len(res))
                    c.metric("SNPها",int((res["نوع تغییر"]=="جایگزینی (SNP)").sum()) if not res.empty else 0)
                if res.empty:
                    st.success("هیچ تفاوتی بین توالی مرجع و نمونه پیدا نشد.")
                else:
                    st.dataframe(res,use_container_width=True)
                    st.download_button("دانلود گزارش اثر جهش‌ها CSV",res.to_csv(index=False).encode("utf-8-sig"),
                                       "mutation_effects_stage17.csv","text/csv")
                    counts=res["اثر احتمالی"].value_counts().rename_axis("اثر").reset_index(name="تعداد")
                    fig=px.bar(counts,x="اثر",y="تعداد",color="اثر",title="خلاصه اثرهای احتمالی")
                    fig.update_layout(paper_bgcolor="#050505",plot_bgcolor="#101010",font_color="white",xaxis_tickangle=-25)
                    st.plotly_chart(fig,use_container_width=True)
            st.warning("محدودیت علمی: ترجمه کدونی فقط با انتخاب فرض CDS و در نبود درج/حذف انجام می‌شود. این خروجی پیش‌بینی بالینی یا اثبات بیماری‌زایی نیست. برای تفسیر واقعی باید رونوشت، مختصات CDS، جهت ژن، فاز GFF/GTF و ابزارهای استاندارد واریانت‌آنوتیشن بررسی شوند.")
        except Exception as e:
            st.error("تحلیل اثر جهش ناموفق بود: "+str(e))


# مرحله ۱۸: ارتباط ژن‌ها و بیماری‌ها بر اساس جدول مرجع بارگذاری‌شده
elif page=="مرحله ۱۸ — ارتباط ژن و بیماری":
    st.title("🧬 مرحله ۱۸ — بررسی ارتباط ژن‌ها و بیماری‌ها")
    st.write("این بخش ژن‌های موجود در داده‌های پروژه را با یک جدول ارتباط ژن–بیماری که خودت از منبع معتبر تهیه می‌کنی مقایسه می‌کند.")
    st.info("فایل CSV یا Excel باید حداقل دو ستون داشته باشد: gene و disease. این بخش از داده‌های ورودی استفاده می‌کند و خودش ارتباط بیماری را از روی نام ژن حدس نمی‌زند.")
    disease_file=st.file_uploader("بارگذاری جدول ژن–بیماری",type=["csv","xlsx","xls"],key="disease_map_18")
    if disease_file is not None:
        try:
            if disease_file.name.lower().endswith('.csv'):
                mapping=pd.read_csv(disease_file)
            else:
                mapping=pd.read_excel(disease_file)
            mapping.columns=[str(c).strip().lower() for c in mapping.columns]
            gene_col=next((c for c in mapping.columns if c in ["gene","gene_symbol","symbol","gene id","gene_id"]),None)
            disease_col=next((c for c in mapping.columns if c in ["disease","disease_name","condition","trait"]),None)
            if not gene_col or not disease_col:
                st.error("ستون‌های ژن و بیماری شناسایی نشدند. نام ستون‌ها را gene و disease قرار بده.")
            else:
                mapping=mapping[[gene_col,disease_col]].dropna().copy()
                mapping.columns=["Gene","Disease"]
                mapping["Gene"]=mapping["Gene"].astype(str).str.strip()
                mapping["Disease"]=mapping["Disease"].astype(str).str.strip()
                mapping=mapping[(mapping.Gene!="")&(mapping.Disease!="")].drop_duplicates()
                st.metric("تعداد ارتباط‌های یکتا در فایل",len(mapping))
                gene_source=st.radio("مجموعه ژن‌های پروژه",["فایل شبکه ژنی","فایل بیان ژن","ورود دستی"],horizontal=True,key="gene_source_18")
                selected_genes=[]
                if gene_source=="فایل شبکه ژنی":
                    npth=saved_path("network")
                    if npth:
                        ndf=pd.read_csv(npth)
                        if {"source","target"}.issubset(ndf.columns):
                            selected_genes=pd.concat([ndf.source,ndf.target]).dropna().astype(str).str.strip().tolist()
                        else: st.error("فایل شبکه باید ستون‌های source و target داشته باشد.")
                    else: st.warning("فایل شبکه ژنی ذخیره نشده است.")
                elif gene_source=="فایل بیان ژن":
                    ep=saved_path("expression")
                    if ep:
                        try: selected_genes=expression_read(ep)["Gene"].dropna().astype(str).str.strip().tolist()
                        except Exception as e: st.error("خواندن فایل بیان ژن ناموفق بود: "+str(e))
                    else: st.warning("فایل بیان ژن ذخیره نشده است.")
                else:
                    raw=st.text_area("ژن‌ها را با کاما یا خط جدید جدا کن",key="manual_genes_18")
                    import re
                    selected_genes=re.split(r"[,;\s]+",raw.strip()) if raw.strip() else []
                selected_genes=sorted(set(x.upper() for x in selected_genes if x and x.lower()!="nan"))
                if selected_genes:
                    mapping["Gene_key"]=mapping.Gene.str.upper()
                    hits=mapping[mapping.Gene_key.isin(selected_genes)].drop(columns="Gene_key")
                    st.metric("ژن‌های منطبق با جدول بیماری",hits.Gene.nunique() if not hits.empty else 0)
                    if hits.empty:
                        st.warning("در جدول بارگذاری‌شده برای ژن‌های انتخابی ارتباطی پیدا نشد.")
                    else:
                        st.dataframe(hits,use_container_width=True)
                        disease_counts=hits.groupby("Disease").Gene.nunique().sort_values(ascending=False).head(20).reset_index(name="تعداد ژن")
                        fig=px.bar(disease_counts,x="تعداد ژن",y="Disease",orientation="h",title="بیماری‌ها بر اساس تعداد ژن منطبق")
                        fig.update_layout(paper_bgcolor="#050505",plot_bgcolor="#101010",font_color="white",yaxis={"categoryorder":"total ascending"})
                        st.plotly_chart(fig,use_container_width=True)
                        st.download_button("دانلود ارتباط‌های منطبق CSV",hits.to_csv(index=False).encode("utf-8-sig"),"gene_disease_matches_stage18.csv","text/csv")
                else:
                    st.warning("مجموعه ژنی برای مقایسه خالی است.")
        except Exception as e:
            st.error("خواندن جدول ژن–بیماری ناموفق بود: "+str(e))
    st.warning("ارتباط‌ها فقط به اندازه اعتبار و نسخه منبعی که بارگذاری کرده‌ای قابل اتکا هستند. هم‌پوشانی ژن به‌تنهایی رابطه علّی یا تشخیص بیماری را ثابت نمی‌کند.")

# مرحله ۱۹: نمایش سه‌بعدی ساختار اتمی و شبکه
elif page=="مرحله ۱۹ — نمایش سه‌بعدی پیشرفته":
    st.title("🧬 مرحله ۱۹ — نمایش سه‌بعدی پیشرفته")
    st.write("نمایش ساختار اتمی از فایل PDB یا شبکه ژنی سه‌بعدی از فایل شبکه ذخیره‌شده.")
    mode=st.radio("نوع نمایش",["ساختار اتمی PDB","شبکه ژنی سه‌بعدی"],horizontal=True,key="advanced_3d_mode")
    if mode=="ساختار اتمی PDB":
        pdb=saved_path("structure")
        if not pdb:
            st.warning("ابتدا فایل ساختار با پسوند PDB را در بخش بارگذاری ذخیره کن.")
        else:
            try:
                coords,elements,atom_names=pdb_atoms(pdb,max_atoms=5000)
                atom_df=pd.DataFrame(coords,columns=["X","Y","Z"])
                atom_df["عنصر"]=elements
                atom_df["اتم / باقی‌مانده"]=atom_names
                st.metric("اتم‌های نمایش‌داده‌شده",len(atom_df))
                color_map={"C":"#9e9e9e","N":"#2196f3","O":"#f44336","S":"#ffca28","P":"#ff9800","H":"#eeeeee"}
                fig=go.Figure()
                for el,sub in atom_df.groupby("عنصر"):
                    fig.add_trace(go.Scatter3d(x=sub.X,y=sub.Y,z=sub.Z,mode="markers",name=el,
                        marker=dict(size=3,color=color_map.get(el,"#ab47bc")),
                        text=sub["اتم / باقی‌مانده"],hovertemplate="%{text}<extra>عنصر "+str(el)+"</extra>"))
                fig.update_layout(paper_bgcolor="#050505",font_color="white",height=720,
                    scene=dict(bgcolor="#050505",xaxis_title="X (Å)",yaxis_title="Y (Å)",zaxis_title="Z (Å)",aspectmode="data"))
                st.plotly_chart(fig,use_container_width=True)
                st.caption("نمایش بر اساس مختصات اتمی فایل PDB است. در فایل‌های بزرگ ممکن است برای سرعت، بخشی از اتم‌ها نمونه‌برداری شود؛ کیفیت ساختار به فایل ورودی وابسته است.")
            except Exception as e: st.error("نمایش PDB ناموفق بود: "+str(e))
    else:
        npth=saved_path("network")
        if not npth:
            st.warning("ابتدا فایل شبکه ژنی با ستون‌های source و target را ذخیره کن.")
        else:
            try:
                graph,_=network_analyze(pd.read_csv(npth))
                if graph.number_of_nodes()==0: st.warning("شبکه خالی است.")
                else:
                    layout=nx.spring_layout(graph,dim=3,seed=42)
                    node_list=list(graph.nodes())
                    xyz=np.array([layout[n] for n in node_list])
                    degrees=np.array([graph.degree(n) for n in node_list])
                    edge_x=[]; edge_y=[]; edge_z=[]
                    for u,v in graph.edges():
                        x,y,z=layout[u]; x2,y2,z2=layout[v]
                        edge_x.extend([x,x2,None]); edge_y.extend([y,y2,None]); edge_z.extend([z,z2,None])
                    fig=go.Figure()
                    fig.add_trace(go.Scatter3d(x=edge_x,y=edge_y,z=edge_z,mode="lines",line=dict(color="#666",width=2),hoverinfo="skip",name="ارتباط‌ها"))
                    fig.add_trace(go.Scatter3d(x=xyz[:,0],y=xyz[:,1],z=xyz[:,2],mode="markers+text" if len(node_list)<=80 else "markers",
                        text=node_list if len(node_list)<=80 else None, textposition="top center",
                        marker=dict(size=np.clip(degrees+4,5,18),color=degrees,colorscale="Turbo",showscale=True,colorbar=dict(title="Degree")),
                        hovertext=[f"{n} | Degree={graph.degree(n)}" for n in node_list],hoverinfo="text",name="ژن‌ها"))
                    fig.update_layout(paper_bgcolor="#050505",font_color="white",height=720,
                        scene=dict(bgcolor="#050505",xaxis=dict(visible=False),yaxis=dict(visible=False),zaxis=dict(visible=False)))
                    st.plotly_chart(fig,use_container_width=True)
                    st.caption("مکان ژن‌ها با الگوریتم چیدمان شبکه محاسبه شده و مختصات فیزیکی یا موقعیت کروموزومی واقعی نیست.")
            except Exception as e: st.error("ساخت شبکه سه‌بعدی ناموفق بود: "+str(e))

# مرحله ۲۰: اعتبارسنجی و کنترل کیفیت داده‌ها
elif page=="مرحله ۲۰ — اعتبارسنجی و کنترل کیفیت":
    st.title("✅ مرحله ۲۰ — اعتبارسنجی و کنترل کیفیت")
    st.write("این صفحه کنترل‌های پایه روی فایل‌های ورودی را اجرا می‌کند و گزارش قابل دانلود می‌سازد. کنترل کیفیت جایگزین بازبینی تخصصی زیستی نیست.")
    if st.button("اجرای کنترل کیفیت همه فایل‌ها",type="primary"):
        checks=[]
        def add_check(name,status,detail): checks.append({"بخش":name,"وضعیت":status,"جزئیات":str(detail)})
        for kind,label in [("reference","DNA مرجع"),("sample","DNA نمونه")]:
            path=saved_path(kind)
            if not path: add_check(label,"نیازمند فایل","فایل FASTA بارگذاری نشده است.")
            else:
                try:
                    seq=fasta_read(path)
                    invalid=sorted(set(seq)-set("ACGTN"))
                    add_check(label,"معتبر" if seq and not invalid else "هشدار",f"طول={len(seq)}؛ بازهای نامعتبر={invalid if invalid else 'ندارد'}")
                except Exception as e: add_check(label,"خطا",e)
        path=saved_path("network")
        if not path: add_check("شبکه ژنی","نیازمند فایل","فایل شبکه موجود نیست.")
        else:
            try:
                df=pd.read_csv(path)
                if not {"source","target"}.issubset(df.columns): raise ValueError("ستون‌های source و target لازم‌اند.")
                missing=int(df[["source","target"]].isna().any(axis=1).sum())
                graph,metrics=network_analyze(df)
                loops=nx.number_of_selfloops(graph)
                add_check("شبکه ژنی","معتبر" if missing==0 and loops==0 else "هشدار",f"گره={graph.number_of_nodes()}؛ یال={graph.number_of_edges()}؛ ردیف ناقص={missing}؛ self-loop={loops}")
            except Exception as e: add_check("شبکه ژنی","خطا",e)
        path=saved_path("expression")
        if not path: add_check("بیان ژن","نیازمند فایل","ماتریس بیان موجود نیست.")
        else:
            try:
                df=expression_read(path)
                numeric=df.drop(columns=["Gene"],errors="ignore").apply(pd.to_numeric,errors="coerce")
                na=int(numeric.isna().sum().sum())
                dup=int(df["Gene"].astype(str).duplicated().sum()) if "Gene" in df else 0
                add_check("بیان ژن","معتبر" if na==0 and dup==0 else "هشدار",f"ژن={len(df)}؛ نمونه/ستون عددی={numeric.shape[1]}؛ مقدار غیرعددی/خالی={na}؛ شناسه تکراری={dup}")
            except Exception as e: add_check("بیان ژن","خطا",e)
        path=saved_path("annotation")
        if not path: add_check("حاشیه‌نویسی","اختیاری/موجود نیست","برای اطلاعات ژن از GFF3/GTF استفاده می‌شود.")
        else:
            try:
                ann=parse_annotation(path)
                invalid=int((pd.to_numeric(ann.Start,errors="coerce")>pd.to_numeric(ann.End,errors="coerce")).sum())
                add_check("حاشیه‌نویسی","معتبر" if invalid==0 else "هشدار",f"ردیف={len(ann)}؛ بازه با شروع بعد از پایان={invalid}")
            except Exception as e: add_check("حاشیه‌نویسی","خطا",e)
        path=saved_path("structure")
        if not path: add_check("ساختار PDB","اختیاری/موجود نیست","برای نمایش اتمی سه‌بعدی لازم است.")
        else:
            try:
                xyz,els,names=pdb_atoms(path,max_atoms=5000)
                add_check("ساختار PDB","معتبر",f"اتم‌های خوانده‌شده/نمونه‌برداری‌شده={len(xyz)}؛ عناصر={sorted(set(els))}")
            except Exception as e: add_check("ساختار PDB","خطا",e)
        report=pd.DataFrame(checks)
        st.session_state["qc20_report"]=report
    if "qc20_report" in st.session_state:
        report=st.session_state["qc20_report"]
        a,b,c=st.columns(3)
        a.metric("کنترل‌های ثبت‌شده",len(report))
        b.metric("معتبر",int((report["وضعیت"]=="معتبر").sum()))
        c.metric("خطا",int((report["وضعیت"]=="خطا").sum()))
        st.dataframe(report,use_container_width=True)
        st.download_button("دانلود گزارش کنترل کیفیت CSV",report.to_csv(index=False).encode("utf-8-sig"),"quality_control_stage20.csv","text/csv")
        st.download_button("دانلود گزارش متنی",report.to_string(index=False).encode("utf-8-sig"),"quality_control_stage20.txt","text/plain")
    st.warning("وضعیت «معتبر» فقط یعنی کنترل‌های فنی پایه این صفحه موفق بوده‌اند؛ صحت زیستی، شناسه ژن، گونه، جهت و چارچوب CDS، کیفیت آزمایش و تفسیر بالینی باید جداگانه تأیید شوند.")
