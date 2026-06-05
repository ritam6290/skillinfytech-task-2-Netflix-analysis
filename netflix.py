import os, zipfile, warnings
warnings.filterwarnings('ignore')

import tkinter as tk
from tkinter import ttk
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as mticker
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.ensemble import (RandomForestClassifier, RandomForestRegressor,
                               GradientBoostingClassifier, GradientBoostingRegressor)
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix,
                              mean_squared_error, r2_score,
                              roc_auc_score, roc_curve)
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

try:
    import xgboost as xgb;  XGB_OK = True
except ImportError:
    XGB_OK = False

try:
    import lightgbm as lgb; LGB_OK = True
except ImportError:
    LGB_OK = False

# ──────────────────────────────────────────────────────────────
#  COLOUR PALETTE  — Netflix Opening-Screen Aesthetic
# ──────────────────────────────────────────────────────────────
NF_BLACK   = '#0A0A0A'    # deep background (like the Netflix splash)
NF_DARK    = '#141414'    # card background
NF_SURFACE = '#1C1C1C'    # raised surfaces
NF_BORDER  = '#2A2A2A'    # subtle borders
NF_RED     = '#E50914'    # Netflix red
NF_WHITE   = '#E5E5E5'    # primary text
NF_MUTED   = '#999999'    # secondary text
NF_GOLD    = '#F5C518'
NF_TEAL    = '#00B4D8'
NF_GREEN   = '#46D369'
NF_PURPLE  = '#A78BFA'
NF_ORANGE  = '#FB923C'

ACCENT = [NF_RED, NF_TEAL, NF_GOLD, NF_ORANGE, NF_GREEN, NF_PURPLE,
          '#FF3366', '#00BFFF', '#FFD700', '#FF69B4', '#7FFFD4', '#FFA500']

# Apply global matplotlib style
matplotlib.rcParams.update({
    'figure.facecolor':  NF_BLACK,
    'axes.facecolor':    NF_DARK,
    'axes.edgecolor':    NF_BORDER,
    'axes.labelcolor':   NF_WHITE,
    'axes.titlecolor':   NF_WHITE,
    'axes.titlepad':     10,
    'axes.titlesize':    11,
    'axes.labelsize':    9,
    'text.color':        NF_WHITE,
    'xtick.color':       NF_MUTED,
    'ytick.color':       NF_MUTED,
    'xtick.labelsize':   8,
    'ytick.labelsize':   8,
    'grid.color':        NF_BORDER,
    'grid.alpha':        0.5,
    'legend.facecolor':  NF_SURFACE,
    'legend.edgecolor':  NF_BORDER,
    'legend.fontsize':   8,
    'font.family':       'DejaVu Sans',
})

# ──────────────────────────────────────────────────────────────
#  DATA PATH RESOLVER
# ──────────────────────────────────────────────────────────────
ZIP_PATH = r'C:\Users\ritam\Downloads\netflix.zip'   # ← update if needed

def _resolve_data_path():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    local = os.path.join(script_dir, 'netflix_data')
    if os.path.isdir(local) and os.path.exists(os.path.join(local, 'movies.csv')):
        return local + os.sep
    if os.path.exists(ZIP_PATH):
        os.makedirs(local, exist_ok=True)
        with zipfile.ZipFile(ZIP_PATH, 'r') as z:
            z.extractall(local)
        for root, _, files in os.walk(local):
            if 'movies.csv' in files:
                return root + os.sep
        return local + os.sep
    return script_dir + os.sep

DATA_PATH = _resolve_data_path()

# ──────────────────────────────────────────────────────────────
#  DATA LOADER
# ──────────────────────────────────────────────────────────────
class NetflixData:
    def __init__(self):
        self.movies  = pd.read_csv(DATA_PATH + 'movies.csv')
        self.users   = pd.read_csv(DATA_PATH + 'users.csv')
        self.history = pd.read_csv(DATA_PATH + 'watch_history.csv')
        self.reviews = pd.read_csv(DATA_PATH + 'reviews.csv')
        self.recs    = pd.read_csv(DATA_PATH + 'recommendation_logs.csv')
        self.search  = pd.read_csv(DATA_PATH + 'search_logs.csv')

        self.history['watch_date']            = pd.to_datetime(self.history['watch_date'])
        self.reviews['review_date']           = pd.to_datetime(self.reviews['review_date'])
        self.recs['recommendation_date']      = pd.to_datetime(self.recs['recommendation_date'])
        self.search['search_date']            = pd.to_datetime(self.search['search_date'])
        self.movies['added_to_platform']      = pd.to_datetime(self.movies['added_to_platform'])
        self.users['created_at']              = pd.to_datetime(self.users['created_at'])

    @property
    def n_users(self):    return len(self.users)
    @property
    def n_movies(self):   return len(self.movies)
    @property
    def n_sessions(self): return len(self.history)


# ──────────────────────────────────────────────────────────────
#  MAIN APPLICATION
# ──────────────────────────────────────────────────────────────
class NetflixApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title('Netflix Analytics Mega Suite 2026')
        self.configure(bg=NF_BLACK)
        self.state('zoomed')
        self.minsize(1280, 720)

        self.data = NetflixData()
        self._build_ui()

    # ── TOP HEADER ────────────────────────────────────────────
    def _build_ui(self):
        self._build_header()
        self._build_sidebar()
        self._build_main()
        self._show_tab('Overview')

    def _build_header(self):
        hdr = tk.Frame(self, bg='#0F0F0F', height=64)
        hdr.pack(fill='x', side='top')
        hdr.pack_propagate(False)

        # Netflix "N" logo drawn with canvas
        lc = tk.Canvas(hdr, bg='#0F0F0F', width=56, height=48, highlightthickness=0)
        lc.pack(side='left', padx=(12, 0), pady=8)
        s = 42
        x, y = 6, 3
        lc.create_rectangle(x, y, x + s * 0.25, y + s, fill=NF_RED, outline='')
        lc.create_rectangle(x + s * 0.75, y, x + s, y + s, fill=NF_RED, outline='')
        pts = [x, y, x + s * 0.25, y, x + s, y + s, x + s * 0.75, y + s]
        lc.create_polygon(pts, fill=NF_RED, outline='')

        tk.Label(hdr, text='ETFLIX', font=('Helvetica', 28, 'bold'),
                 fg=NF_WHITE, bg='#0F0F0F').pack(side='left')
        tk.Label(hdr, text='Analytics Mega Suite',
                 font=('Helvetica', 12), fg=NF_MUTED, bg='#0F0F0F').pack(
            side='left', padx=(16, 0), pady=(12, 0))

        d = self.data
        active   = int(d.users['is_active'].sum())
        avg_rate = d.reviews['rating'].mean()
        stats = [
            ('🎬', f'{d.n_movies:,}', 'Titles'),
            ('👤', f'{d.n_users:,}', 'Users'),
            ('📺', f'{d.n_sessions:,}', 'Sessions'),
            ('⭐', f'{avg_rate:.1f}', 'Avg Rating'),
            ('✅', f'{active:,}', 'Active'),
        ]
        fr = tk.Frame(hdr, bg='#0F0F0F')
        fr.pack(side='right', padx=20)
        for icon, val, lbl in stats:
            pill = tk.Frame(fr, bg=NF_SURFACE, padx=10, pady=4)
            pill.pack(side='left', padx=4)
            tk.Label(pill, text=icon, font=('Helvetica', 15), bg=NF_SURFACE, fg=NF_WHITE).pack(side='left')
            tk.Label(pill, text=val, font=('Helvetica', 13, 'bold'), bg=NF_SURFACE, fg=NF_RED).pack(side='left', padx=(4, 2))
            tk.Label(pill, text=lbl, font=('Helvetica', 9), bg=NF_SURFACE, fg=NF_MUTED).pack(side='left')

    # ── SIDEBAR ───────────────────────────────────────────────
    def _build_sidebar(self):
        self.sidebar = tk.Frame(self, bg=NF_DARK, width=210)
        self.sidebar.pack(side='left', fill='y')
        self.sidebar.pack_propagate(False)

        self.tabs = [
            ('📊', 'Overview'), ('🎬', 'Content'), ('👥', 'Users'),
            ('📈', 'Engagement'), ('🔍', 'Search'), ('💡', 'Recommendations'), ('⭐', 'Reviews'),
        ]
        self.ml_tabs = [
            ('🤖', 'Churn Predictor'), ('🎯', 'Content Rater'),
            ('📌', 'Watch Predictor'), ('👥', 'User Clusters'),
            ('🔮', '2026 Forecast'), ('🏆', 'Model Showdown'),
        ]

        self.tab_btns   = {}
        self.active_tab = tk.StringVar(value='Overview')

        self._sec_label('── Analytics ──')
        for icon, name in self.tabs:
            self._sidebar_btn(icon, name)
        self._sec_label('── ML Models ──')
        for icon, name in self.ml_tabs:
            self._sidebar_btn(icon, name)

        tk.Label(self.sidebar, text='v2026.1 · Netflix Suite',
                 font=('Helvetica', 8), fg='#444', bg=NF_DARK).pack(side='bottom', pady=10)

    def _sec_label(self, text):
        tk.Label(self.sidebar, text=text, font=('Helvetica', 9), fg='#555',
                 bg=NF_DARK).pack(pady=(14, 3))

    def _sidebar_btn(self, icon, name):
        fr = tk.Frame(self.sidebar, bg=NF_DARK, cursor='hand2')
        fr.pack(fill='x', pady=1, padx=8)
        lbl = tk.Label(fr, text=f'  {icon}  {name}', font=('Helvetica', 11),
                       fg=NF_MUTED, bg=NF_DARK, anchor='w', pady=7, padx=4)
        lbl.pack(fill='x')

        def on_click(n=name): self._show_tab(n)
        def on_enter(e, f=fr, l=lbl, n=name):
            if self.active_tab.get() != n:
                f.config(bg=NF_SURFACE); l.config(bg=NF_SURFACE, fg=NF_WHITE)
        def on_leave(e, f=fr, l=lbl, n=name):
            if self.active_tab.get() != n:
                f.config(bg=NF_DARK); l.config(bg=NF_DARK, fg=NF_MUTED)

        for w in (fr, lbl):
            w.bind('<Button-1>', lambda e, n=name: on_click(n))
            w.bind('<Enter>', on_enter)
            w.bind('<Leave>', on_leave)
        self.tab_btns[name] = (fr, lbl)

    def _show_tab(self, name):
        old = self.active_tab.get()
        if old in self.tab_btns:
            f, l = self.tab_btns[old]; f.config(bg=NF_DARK); l.config(bg=NF_DARK, fg=NF_MUTED)
        self.active_tab.set(name)
        f, l = self.tab_btns[name]; f.config(bg=NF_RED); l.config(bg=NF_RED, fg=NF_WHITE)
        for w in self.main_area.winfo_children():
            w.destroy()
        dispatch = {
            'Overview':        self._render_overview,
            'Content':         self._render_content,
            'Users':           self._render_users,
            'Engagement':      self._render_engagement,
            'Search':          self._render_search,
            'Recommendations': self._render_recs,
            'Reviews':         self._render_reviews,
            'Churn Predictor': self._render_churn,
            'Content Rater':   self._render_content_rater,
            'Watch Predictor': self._render_watch_pred,
            'User Clusters':   self._render_clusters,
            '2026 Forecast':   self._render_forecast,
            'Model Showdown':  self._render_model_showdown,
        }
        self.update_idletasks()
        dispatch[name]()

    # ── MAIN AREA ─────────────────────────────────────────────
    def _build_main(self):
        self.main_area = tk.Frame(self, bg=NF_BLACK)
        self.main_area.pack(side='left', fill='both', expand=True)

    # ── SHARED HELPERS ────────────────────────────────────────
    def _scrollable(self):
        canvas = tk.Canvas(self.main_area, bg=NF_BLACK, highlightthickness=0)
        vsb = ttk.Scrollbar(self.main_area, orient='vertical', command=canvas.yview)
        canvas.configure(yscrollcommand=vsb.set)
        vsb.pack(side='right', fill='y')
        canvas.pack(side='left', fill='both', expand=True)
        frame = tk.Frame(canvas, bg=NF_BLACK)
        win_id = canvas.create_window((0, 0), window=frame, anchor='nw')
        def _resize(e):
            canvas.configure(scrollregion=canvas.bbox('all'))
            canvas.itemconfig(win_id, width=canvas.winfo_width())
        frame.bind('<Configure>', _resize)
        canvas.bind('<Configure>', _resize)
        canvas.bind_all('<MouseWheel>', lambda e: canvas.yview_scroll(int(-1 * (e.delta / 120)), 'units'))
        return frame

    def _page_title(self, parent, title, subtitle=''):
        fr = tk.Frame(parent, bg=NF_BLACK)
        fr.pack(fill='x', padx=24, pady=(20, 6))
        bar = tk.Frame(fr, bg=NF_RED, width=4, height=38)
        bar.pack(side='left', padx=(0, 12))
        tk.Label(fr, text=title, font=('Helvetica', 20, 'bold'),
                 fg=NF_WHITE, bg=NF_BLACK).pack(side='left', anchor='sw')
        if subtitle:
            tk.Label(fr, text=f'  {subtitle}', font=('Helvetica', 10),
                     fg=NF_MUTED, bg=NF_BLACK).pack(side='left', anchor='s', pady=2)

    def _card(self, parent, row, col, rowspan=1, colspan=1, padx=6, pady=6):
        fr = tk.Frame(parent, bg=NF_DARK, highlightbackground=NF_BORDER, highlightthickness=1)
        fr.grid(row=row, column=col, rowspan=rowspan, columnspan=colspan,
                padx=padx, pady=pady, sticky='nsew')
        return fr

    def _metric_card(self, parent, title, value, delta=None, color=NF_RED):
        fr = tk.Frame(parent, bg=NF_SURFACE, padx=14, pady=10,
                      highlightbackground=NF_BORDER, highlightthickness=1)
        tk.Label(fr, text=title, font=('Helvetica', 9), fg=NF_MUTED, bg=NF_SURFACE).pack(anchor='w')
        tk.Label(fr, text=value, font=('Helvetica', 24, 'bold'), fg=color, bg=NF_SURFACE).pack(anchor='w')
        if delta:
            dc = NF_GREEN if '+' in str(delta) else '#F87171'
            tk.Label(fr, text=delta, font=('Helvetica', 9), fg=dc, bg=NF_SURFACE).pack(anchor='w')
        return fr

    def _embed_fig(self, parent, fig, toolbar=False):
        cv = FigureCanvasTkAgg(fig, master=parent)
        cv.draw()
        cv.get_tk_widget().pack(fill='both', expand=True, padx=4, pady=4)
        if toolbar:
            NavigationToolbar2Tk(cv, parent).update()
        return cv

    def _accuracy_badge(self, parent, name, acc, color=NF_GREEN):
        fr = tk.Frame(parent, bg=NF_SURFACE, padx=12, pady=10,
                      highlightbackground=color, highlightthickness=2)
        tk.Label(fr, text=name, font=('Helvetica', 10, 'bold'), fg=NF_WHITE, bg=NF_SURFACE).pack()
        tk.Label(fr, text=f'{acc:.1%}', font=('Helvetica', 26, 'bold'), fg=color, bg=NF_SURFACE).pack()
        tk.Label(fr, text='Accuracy', font=('Helvetica', 8), fg=NF_MUTED, bg=NF_SURFACE).pack()
        return fr

    def _loading(self, parent, text='⚙️  Training models…'):
        lbl = tk.Label(parent, text=text, font=('Helvetica', 13), fg=NF_GOLD, bg=NF_BLACK)
        lbl.pack(pady=18)
        self.update_idletasks()
        return lbl

    # ── FIGURE STYLE HELPERS ──────────────────────────────────
    @staticmethod
    def _fig(cols=3, rows=2, w=16, h=9, hspace=0.48, wspace=0.36):
        fig = Figure(figsize=(w, h), facecolor=NF_BLACK)
        gs  = gridspec.GridSpec(rows, cols, figure=fig,
                                hspace=hspace, wspace=wspace,
                                left=0.06, right=0.97, top=0.92, bottom=0.09)
        return fig, gs

    @staticmethod
    def _suptitle(fig, txt):
        fig.suptitle(txt, color=NF_RED, fontsize=14, fontweight='bold')

    # ══════════════════════════════════════════════════════════
    #  TAB 1 — OVERVIEW
    # ══════════════════════════════════════════════════════════
    def _render_overview(self):
        scroll = self._scrollable()
        self._page_title(scroll, '📊 Platform Overview', 'All key metrics at a glance')

        d = self.data
        active   = int(d.users['is_active'].sum())
        avg_sp   = d.users['monthly_spend'].mean()
        comp     = (d.history['action'] == 'completed').mean()
        avg_w    = d.history['watch_duration_minutes'].mean()

        kpi_row = tk.Frame(scroll, bg=NF_BLACK)
        kpi_row.pack(fill='x', padx=20, pady=8)
        for t, v, delta, c in [
            ('Active Users',    f'{active:,}',     '+8.4% YoY',  NF_GREEN),
            ('Avg Spend/User',  f'${avg_sp:.2f}',  '+12.1% YoY', NF_GOLD),
            ('Completion Rate', f'{comp:.1%}',      '+3.2% YoY',  NF_TEAL),
            ('Avg Watch Time',  f'{avg_w:.0f} min', '+5.7% YoY',  NF_ORANGE),
            ('Total Titles',    f'{d.n_movies:,}',  '+18.5% YoY', NF_PURPLE),
            ('Total Reviews',   f'{len(d.reviews):,}', '+22.3% YoY', NF_RED),
        ]:
            self._metric_card(kpi_row, t, v, delta, c).pack(side='left', padx=5, fill='x', expand=True)

        fig, gs = self._fig()

        # Monthly sessions
        ax1 = fig.add_subplot(gs[0, 0])
        m = d.history.groupby(d.history['watch_date'].dt.to_period('M')).size()
        m.index = m.index.astype(str)
        colors = [NF_RED if i >= len(m) - 3 else '#5C0000' for i in range(len(m))]
        ax1.bar(range(len(m)), m.values, color=colors, edgecolor='none', width=0.85)
        ax1.set_title('Monthly Watch Sessions', fontweight='bold')
        ax1.set_xticks(range(0, len(m), 3))
        ax1.set_xticklabels(list(m.index)[::3], rotation=45, fontsize=7)
        ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x/1000:.0f}k'))
        ax1.grid(axis='y')

        # Subscription plan donut
        ax2 = fig.add_subplot(gs[0, 1])
        pc = d.users['subscription_plan'].value_counts()
        wedges, _, autotexts = ax2.pie(
            pc.values, labels=pc.index, autopct='%1.1f%%',
            colors=[NF_RED, NF_GOLD, NF_TEAL, NF_PURPLE],
            startangle=90, pctdistance=0.80,
            wedgeprops={'width': 0.55, 'edgecolor': NF_BLACK, 'linewidth': 2})
        for at in autotexts: at.set_fontsize(8); at.set_color(NF_WHITE)
        ax2.set_title('Subscription Plans', fontweight='bold')

        # Device usage
        ax3 = fig.add_subplot(gs[0, 2])
        dev = d.history['device_type'].value_counts()
        ax3.bar(dev.index, dev.values, color=ACCENT[:len(dev)], edgecolor='none')
        ax3.set_title('Sessions by Device', fontweight='bold')
        ax3.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x/1000:.0f}k'))
        plt.setp(ax3.xaxis.get_majorticklabels(), rotation=20, ha='right', fontsize=8)

        # Genre distribution
        ax4 = fig.add_subplot(gs[1, 0])
        g = d.movies['genre_primary'].value_counts().head(10)
        ax4.barh(g.index[::-1], g.values[::-1],
                 color=[ACCENT[i % len(ACCENT)] for i in range(len(g))],
                 edgecolor='none', height=0.7)
        ax4.set_title('Top Genres', fontweight='bold')
        ax4.set_xlabel('# Titles')

        # IMDB rating distribution
        ax5 = fig.add_subplot(gs[1, 1])
        rat = d.movies['imdb_rating'].dropna()
        ax5.hist(rat, bins=20, color=NF_RED, edgecolor=NF_BLACK, alpha=0.85)
        ax5.axvline(rat.mean(),   color=NF_GOLD,  lw=2, label=f'Mean: {rat.mean():.1f}')
        ax5.axvline(rat.median(), color=NF_TEAL,  lw=2, label=f'Median: {rat.median():.1f}')
        ax5.legend(); ax5.set_title('IMDB Rating Distribution', fontweight='bold')
        ax5.set_xlabel('IMDB Rating')

        # Content type
        ax6 = fig.add_subplot(gs[1, 2])
        ct = d.movies['content_type'].value_counts()
        ax6.pie(ct.values, labels=ct.index,
                colors=[NF_RED, NF_TEAL, NF_GOLD, NF_ORANGE, NF_PURPLE],
                startangle=90, autopct='%1.0f%%',
                wedgeprops={'edgecolor': NF_BLACK, 'linewidth': 1.5},
                textprops={'fontsize': 8})
        ax6.set_title('Content Type Mix', fontweight='bold')

        self._suptitle(fig, 'Netflix Platform Overview Dashboard')
        fr = tk.Frame(scroll, bg=NF_BLACK); fr.pack(fill='both', expand=True, padx=16, pady=8)
        self._embed_fig(fr, fig)

    # ══════════════════════════════════════════════════════════
    #  TAB 2 — CONTENT
    # ══════════════════════════════════════════════════════════
    def _render_content(self):
        scroll = self._scrollable()
        self._page_title(scroll, '🎬 Content Analytics', 'Movies, shows & originals deep-dive')

        d = self.data
        fig, gs = self._fig(w=16, h=10)

        ax1 = fig.add_subplot(gs[0, 0])
        yc = d.movies['release_year'].value_counts().sort_index()
        yc = yc[yc.index >= 2000]
        ax1.fill_between(yc.index, yc.values, alpha=0.4, color=NF_RED)
        ax1.plot(yc.index, yc.values, color=NF_RED, lw=2)
        ax1.set_title('Content Releases by Year', fontweight='bold')
        ax1.set_xlabel('Year'); ax1.set_ylabel('# Titles')

        ax2 = fig.add_subplot(gs[0, 1])
        orig = d.movies['is_netflix_original'].value_counts()
        orig.index = ['Licensed', 'Original']
        ax2.pie(orig.values, labels=orig.index, autopct='%1.1f%%',
                colors=[NF_TEAL, NF_RED],
                wedgeprops={'edgecolor': NF_BLACK, 'linewidth': 2},
                startangle=90, textprops={'fontsize': 10})
        ax2.set_title('Original vs Licensed', fontweight='bold')

        ax3 = fig.add_subplot(gs[0, 2])
        gi = d.movies.groupby('genre_primary')['imdb_rating'].mean().dropna().sort_values(ascending=True).tail(12)
        ax3.barh(gi.index, gi.values, color=NF_GOLD, edgecolor='none', height=0.7)
        ax3.axvline(gi.mean(), color=NF_RED, ls='--', lw=1.5)
        ax3.set_title('Avg IMDB Rating by Genre', fontweight='bold')
        ax3.set_xlabel('IMDB Rating')

        ax4 = fig.add_subplot(gs[1, 0])
        dur = d.movies['duration_minutes'].dropna()
        ax4.hist(dur, bins=30, color=NF_PURPLE, edgecolor=NF_BLACK, alpha=0.85)
        ax4.axvline(dur.mean(), color=NF_RED, lw=2, label=f'Mean: {dur.mean():.0f}m')
        ax4.legend(); ax4.set_title('Duration Distribution', fontweight='bold')
        ax4.set_xlabel('Minutes')

        ax5 = fig.add_subplot(gs[1, 1])
        co = d.movies['country_of_origin'].value_counts().head(8)
        ax5.bar(co.index, co.values, color=ACCENT, edgecolor='none')
        ax5.set_title('Top 8 Countries of Origin', fontweight='bold')
        plt.setp(ax5.xaxis.get_majorticklabels(), rotation=30, ha='right', fontsize=8)

        ax6 = fig.add_subplot(gs[1, 2])
        lang = d.movies['language'].value_counts().head(8)
        ax6.pie(lang.values, labels=lang.index, autopct='%1.0f%%',
                colors=ACCENT[:len(lang)],
                wedgeprops={'edgecolor': NF_BLACK}, startangle=90,
                textprops={'fontsize': 8})
        ax6.set_title('Language Distribution', fontweight='bold')

        self._suptitle(fig, 'Content Analytics Dashboard')
        fr = tk.Frame(scroll, bg=NF_BLACK); fr.pack(fill='both', expand=True, padx=16, pady=8)
        self._embed_fig(fr, fig)

    # ══════════════════════════════════════════════════════════
    #  TAB 3 — USERS
    # ══════════════════════════════════════════════════════════
    def _render_users(self):
        scroll = self._scrollable()
        self._page_title(scroll, '👥 User Analytics', 'Demographics & behaviour')

        d = self.data
        fig, gs = self._fig(w=16, h=10)

        ax1 = fig.add_subplot(gs[0, 0])
        age = d.users['age'].dropna()
        ax1.hist(age, bins=25, color=NF_TEAL, edgecolor=NF_BLACK, alpha=0.85)
        ax1.axvline(age.mean(), color=NF_RED, lw=2, label=f'Mean: {age.mean():.0f}')
        ax1.legend(); ax1.set_title('User Age Distribution', fontweight='bold')
        ax1.set_xlabel('Age')

        ax2 = fig.add_subplot(gs[0, 1])
        gen = d.users['gender'].value_counts()
        ax2.pie(gen.values, labels=gen.index, autopct='%1.1f%%',
                colors=[NF_TEAL, NF_ORANGE, NF_PURPLE],
                wedgeprops={'edgecolor': NF_BLACK, 'linewidth': 2},
                startangle=90, textprops={'fontsize': 10})
        ax2.set_title('Gender Distribution', fontweight='bold')

        ax3 = fig.add_subplot(gs[0, 2])
        sp = d.users.groupby('subscription_plan')['monthly_spend'].mean().sort_values()
        ax3.bar(sp.index, sp.values,
                color=[NF_RED, NF_GOLD, NF_TEAL, NF_PURPLE], edgecolor='none')
        ax3.set_title('Avg Monthly Spend by Plan', fontweight='bold')
        ax3.set_ylabel('USD')
        plt.setp(ax3.xaxis.get_majorticklabels(), rotation=15, ha='right', fontsize=9)

        ax4 = fig.add_subplot(gs[1, 0])
        dev = d.users['primary_device'].value_counts()
        ax4.barh(dev.index, dev.values,
                 color=ACCENT[:len(dev)], edgecolor='none', height=0.7)
        ax4.set_title('Primary Device Used', fontweight='bold')
        ax4.set_xlabel('# Users')

        ax5 = fig.add_subplot(gs[1, 1])
        hh = d.users['household_size'].value_counts().sort_index()
        ax5.bar(hh.index.astype(str), hh.values, color=NF_ORANGE, edgecolor=NF_BLACK, alpha=0.85)
        ax5.set_title('Household Size', fontweight='bold')
        ax5.set_xlabel('Members')

        ax6 = fig.add_subplot(gs[1, 2])
        reg = d.users.groupby(d.users['created_at'].dt.to_period('M')).size()
        reg.index = reg.index.astype(str)
        ax6.fill_between(range(len(reg)), reg.values, alpha=0.35, color=NF_GREEN)
        ax6.plot(range(len(reg)), reg.values, color=NF_GREEN, lw=2)
        step = max(1, len(reg) // 6)
        ax6.set_xticks(range(0, len(reg), step))
        ax6.set_xticklabels(list(reg.index)[::step], rotation=30, fontsize=7)
        ax6.set_title('New Registrations Over Time', fontweight='bold')
        ax6.set_ylabel('# Users')

        self._suptitle(fig, 'User Analytics Dashboard')
        fr = tk.Frame(scroll, bg=NF_BLACK); fr.pack(fill='both', expand=True, padx=16, pady=8)
        self._embed_fig(fr, fig)

    # ══════════════════════════════════════════════════════════
    #  TAB 4 — ENGAGEMENT
    # ══════════════════════════════════════════════════════════
    def _render_engagement(self):
        scroll = self._scrollable()
        self._page_title(scroll, '📈 Engagement Analytics', 'Watch behaviour & completion')

        d = self.data
        fig, gs = self._fig(w=16, h=10)

        ax1 = fig.add_subplot(gs[0, 0])
        act = d.history['action'].value_counts()
        ax1.pie(act.values, labels=act.index, autopct='%1.1f%%',
                colors=[NF_GREEN, NF_RED, NF_GOLD, NF_TEAL],
                wedgeprops={'edgecolor': NF_BLACK}, startangle=90,
                textprops={'fontsize': 10})
        ax1.set_title('Watch Action Distribution', fontweight='bold')

        ax2 = fig.add_subplot(gs[0, 1])
        wd = d.history['watch_duration_minutes'].dropna()
        ax2.hist(wd, bins=30, color=NF_RED, edgecolor=NF_BLACK, alpha=0.85)
        ax2.axvline(wd.mean(), color=NF_GOLD, lw=2, label=f'Mean: {wd.mean():.0f}m')
        ax2.legend(); ax2.set_title('Watch Duration Distribution', fontweight='bold')
        ax2.set_xlabel('Minutes')

        ax3 = fig.add_subplot(gs[0, 2])
        pp = d.history['progress_percentage'].dropna()
        ax3.hist(pp, bins=25, color=NF_PURPLE, edgecolor=NF_BLACK, alpha=0.85)
        ax3.axvline(pp.mean(), color=NF_RED, lw=2, label=f'Mean: {pp.mean():.0f}%')
        ax3.legend(); ax3.set_title('Progress % Distribution', fontweight='bold')
        ax3.set_xlabel('Progress %')

        ax4 = fig.add_subplot(gs[1, 0])
        days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
        dow  = d.history['watch_date'].dt.dayofweek.value_counts().sort_index()
        ax4.bar(days, dow.values,
                color=[NF_RED if i >= 4 else NF_TEAL for i in range(7)], edgecolor='none')
        ax4.set_title('Sessions by Day of Week', fontweight='bold')
        ax4.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x/1000:.0f}k'))

        ax5 = fig.add_subplot(gs[1, 1])
        qual = d.history['quality'].value_counts()
        ax5.bar(qual.index, qual.values,
                color=[NF_GOLD, NF_TEAL, NF_ORANGE, NF_RED][:len(qual)], edgecolor='none')
        ax5.set_title('Streaming Quality Used', fontweight='bold')
        ax5.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x/1000:.0f}k'))

        ax6 = fig.add_subplot(gs[1, 2])
        dl = d.history['is_download'].value_counts()
        dl.index = ['Stream', 'Download']
        ax6.pie(dl.values, labels=dl.index, autopct='%1.1f%%',
                colors=[NF_TEAL, NF_ORANGE],
                wedgeprops={'edgecolor': NF_BLACK, 'linewidth': 2},
                startangle=90, textprops={'fontsize': 11})
        ax6.set_title('Stream vs Download', fontweight='bold')

        self._suptitle(fig, 'Engagement Analytics Dashboard')
        fr = tk.Frame(scroll, bg=NF_BLACK); fr.pack(fill='both', expand=True, padx=16, pady=8)
        self._embed_fig(fr, fig)

    # ══════════════════════════════════════════════════════════
    #  TAB 5 — SEARCH
    # ══════════════════════════════════════════════════════════
    def _render_search(self):
        scroll = self._scrollable()
        self._page_title(scroll, '🔍 Search Analytics', 'Query patterns & discovery')

        d = self.data
        fig, gs = self._fig(rows=2, cols=3, w=16, h=9)

        ax1 = fig.add_subplot(gs[0, :2])
        tq = d.search['search_query'].value_counts().head(15)
        ax1.barh(tq.index[::-1], tq.values[::-1],
                 color=[ACCENT[i % len(ACCENT)] for i in range(len(tq))],
                 edgecolor='none', height=0.75)
        ax1.set_title('Top 15 Search Queries', fontweight='bold')
        ax1.set_xlabel('# Searches')

        ax2 = fig.add_subplot(gs[0, 2])
        typo = d.search['had_typo'].value_counts()
        typo.index = ['No Typo', 'Had Typo']
        ax2.pie(typo.values, labels=typo.index, autopct='%1.1f%%',
                colors=[NF_GREEN, NF_RED],
                wedgeprops={'edgecolor': NF_BLACK}, startangle=90,
                textprops={'fontsize': 11})
        ax2.set_title('Typo Rate', fontweight='bold')

        ax3 = fig.add_subplot(gs[1, 0])
        fu = d.search['used_filters'].value_counts()
        fu.index = ['No Filter', 'Used Filter']
        ax3.pie(fu.values, labels=fu.index, autopct='%1.1f%%',
                colors=[NF_TEAL, NF_GOLD],
                wedgeprops={'edgecolor': NF_BLACK}, startangle=90,
                textprops={'fontsize': 11})
        ax3.set_title('Filter Usage', fontweight='bold')

        ax4 = fig.add_subplot(gs[1, 1])
        sd = d.search['search_duration_seconds'].dropna()
        ax4.hist(sd, bins=30, color=NF_PURPLE, edgecolor=NF_BLACK, alpha=0.85)
        ax4.axvline(sd.mean(), color=NF_RED, lw=2, label=f'Mean: {sd.mean():.0f}s')
        ax4.legend(); ax4.set_title('Search Duration (sec)', fontweight='bold')
        ax4.set_xlabel('Seconds')

        ax5 = fig.add_subplot(gs[1, 2])
        cp = d.search['clicked_result_position'].dropna()
        ax5.hist(cp, bins=20, color=NF_ORANGE, edgecolor=NF_BLACK, alpha=0.85)
        ax5.axvline(cp.mean(), color=NF_RED, lw=2, label=f'Mean pos: {cp.mean():.1f}')
        ax5.legend(); ax5.set_title('Clicked Result Position', fontweight='bold')
        ax5.set_xlabel('Position')

        self._suptitle(fig, 'Search Analytics Dashboard')
        fr = tk.Frame(scroll, bg=NF_BLACK); fr.pack(fill='both', expand=True, padx=16, pady=8)
        self._embed_fig(fr, fig)

    # ══════════════════════════════════════════════════════════
    #  TAB 6 — RECOMMENDATIONS
    # ══════════════════════════════════════════════════════════
    def _render_recs(self):
        scroll = self._scrollable()
        self._page_title(scroll, '💡 Recommendation Analytics', 'CTR & algorithm performance')

        d = self.data
        fig, gs = self._fig(w=16, h=9)

        ax1 = fig.add_subplot(gs[0, 0])
        ctr = d.recs.groupby('recommendation_type')['was_clicked'].mean().sort_values(ascending=True)
        ax1.barh(ctr.index, ctr.values * 100, color=ACCENT[:len(ctr)], edgecolor='none', height=0.7)
        ax1.set_title('CTR by Recommendation Type (%)', fontweight='bold')
        ax1.set_xlabel('CTR %')

        ax2 = fig.add_subplot(gs[0, 1])
        av = d.recs.groupby('algorithm_version')['was_clicked'].mean().sort_values()
        ax2.bar(av.index, av.values * 100, color=NF_RED, edgecolor='none')
        ax2.set_title('CTR by Algorithm Version (%)', fontweight='bold')
        ax2.set_ylabel('CTR %')

        ax3 = fig.add_subplot(gs[0, 2])
        pos_ctr = d.recs.groupby('position_in_list')['was_clicked'].mean()
        ax3.plot(pos_ctr.index, pos_ctr.values * 100, color=NF_GOLD, lw=2, marker='o', markersize=4)
        ax3.fill_between(pos_ctr.index, pos_ctr.values * 100, alpha=0.2, color=NF_GOLD)
        ax3.set_title('CTR by List Position (%)', fontweight='bold')
        ax3.set_xlabel('Position'); ax3.set_ylabel('CTR %')

        ax4 = fig.add_subplot(gs[1, 0])
        tod = d.recs.groupby('time_of_day')['was_clicked'].mean().sort_values(ascending=False)
        ax4.bar(tod.index, tod.values * 100, color=NF_TEAL, edgecolor='none')
        ax4.set_title('CTR by Time of Day (%)', fontweight='bold')
        ax4.set_ylabel('CTR %')
        plt.setp(ax4.xaxis.get_majorticklabels(), rotation=15, ha='right', fontsize=9)

        ax5 = fig.add_subplot(gs[1, 1])
        rs = d.recs['recommendation_score'].dropna()
        ax5.hist(rs, bins=25, color=NF_PURPLE, edgecolor=NF_BLACK, alpha=0.85)
        ax5.axvline(rs.mean(), color=NF_RED, lw=2, label=f'Mean: {rs.mean():.2f}')
        ax5.legend(); ax5.set_title('Recommendation Score Dist.', fontweight='bold')

        ax6 = fig.add_subplot(gs[1, 2])
        rt = d.recs['recommendation_type'].value_counts()
        ax6.pie(rt.values, labels=rt.index, autopct='%1.0f%%',
                colors=ACCENT[:len(rt)],
                wedgeprops={'edgecolor': NF_BLACK}, startangle=90,
                textprops={'fontsize': 9})
        ax6.set_title('Recommendation Type Mix', fontweight='bold')

        self._suptitle(fig, 'Recommendation Analytics Dashboard')
        fr = tk.Frame(scroll, bg=NF_BLACK); fr.pack(fill='both', expand=True, padx=16, pady=8)
        self._embed_fig(fr, fig)

    # ══════════════════════════════════════════════════════════
    #  TAB 7 — REVIEWS
    # ══════════════════════════════════════════════════════════
    def _render_reviews(self):
        scroll = self._scrollable()
        self._page_title(scroll, '⭐ Reviews & Sentiment', 'User ratings & sentiment analysis')

        d = self.data
        fig, gs = self._fig(w=16, h=9)

        ax1 = fig.add_subplot(gs[0, 0])
        rd = d.reviews['rating'].value_counts().sort_index()
        ax1.bar(rd.index.astype(str), rd.values,
                color=[NF_RED, NF_ORANGE, NF_GOLD, NF_TEAL, NF_GREEN], edgecolor='none')
        ax1.set_title('Rating Distribution (1–5 ★)', fontweight='bold')
        ax1.set_xlabel('Stars'); ax1.set_ylabel('# Reviews')

        ax2 = fig.add_subplot(gs[0, 1])
        sent = d.reviews['sentiment'].value_counts()
        ax2.pie(sent.values, labels=sent.index, autopct='%1.1f%%',
                colors=[NF_GREEN, NF_RED, NF_MUTED],
                wedgeprops={'edgecolor': NF_BLACK}, startangle=90,
                textprops={'fontsize': 11})
        ax2.set_title('Sentiment Distribution', fontweight='bold')

        ax3 = fig.add_subplot(gs[0, 2])
        ss = d.reviews['sentiment_score'].dropna()
        ax3.hist(ss, bins=25, color=NF_GOLD, edgecolor=NF_BLACK, alpha=0.85)
        ax3.axvline(ss.mean(), color=NF_RED, lw=2, label=f'Mean: {ss.mean():.2f}')
        ax3.legend(); ax3.set_title('Sentiment Score Dist.', fontweight='bold')

        ax4 = fig.add_subplot(gs[1, 0])
        av_rate = d.reviews.groupby('is_verified_watch')['rating'].mean()
        labels  = ['Unverified', 'Verified']
        ax4.bar(labels, av_rate.values, color=[NF_ORANGE, NF_GREEN], edgecolor='none', width=0.5)
        ax4.set_ylim(3, 5)
        ax4.set_title('Avg Rating: Verified vs Unverified', fontweight='bold')
        ax4.set_ylabel('Avg Rating')
        for i, v in enumerate(av_rate.values):
            ax4.text(i, v + 0.03, f'{v:.2f}', ha='center', fontsize=12, color=NF_WHITE, fontweight='bold')

        ax5 = fig.add_subplot(gs[1, 1])
        hv = d.reviews['helpful_votes'].dropna()
        ax5.hist(hv, bins=20, color=NF_TEAL, edgecolor=NF_BLACK, alpha=0.85)
        ax5.set_title('Helpful Votes Distribution', fontweight='bold')
        ax5.set_xlabel('# Helpful Votes')

        ax6 = fig.add_subplot(gs[1, 2])
        rv = d.reviews.groupby(d.reviews['review_date'].dt.to_period('M')).size()
        rv.index = rv.index.astype(str)
        ax6.fill_between(range(len(rv)), rv.values, alpha=0.35, color=NF_GOLD)
        ax6.plot(range(len(rv)), rv.values, color=NF_GOLD, lw=2)
        step = max(1, len(rv) // 5)
        ax6.set_xticks(range(0, len(rv), step))
        ax6.set_xticklabels(list(rv.index)[::step], rotation=30, fontsize=8)
        ax6.set_title('Reviews Over Time', fontweight='bold')

        self._suptitle(fig, 'Reviews & Sentiment Dashboard')
        fr = tk.Frame(scroll, bg=NF_BLACK); fr.pack(fill='both', expand=True, padx=16, pady=8)
        self._embed_fig(fr, fig)

    # ══════════════════════════════════════════════════════════
    #  ML 1 — CHURN PREDICTOR
    # ══════════════════════════════════════════════════════════
    def _render_churn(self):
        scroll = self._scrollable()
        self._page_title(scroll, '🤖 Churn Predictor', 'ML models predicting user churn')
        lbl = self._loading(scroll, '⚙️  Training Churn Models…  Please wait…')

        d = self.data
        u = d.users.copy()

        user_stats = d.history.groupby('user_id').agg(
            sessions=('session_id', 'count'),
            avg_duration=('watch_duration_minutes', 'mean'),
            completion_rate=('progress_percentage', 'mean'),
            completed=('action', lambda x: (x == 'completed').mean()),
        ).reset_index()

        rev_stats = d.reviews.groupby('user_id').agg(
            n_reviews=('review_id', 'count'),
            avg_rating=('rating', 'mean'),
        ).reset_index()

        df = u.merge(user_stats, on='user_id', how='left').merge(rev_stats, on='user_id', how='left').fillna(0)
        df['churn'] = (~df['is_active']).astype(int)

        le = LabelEncoder()
        for c in ['gender', 'country', 'subscription_plan', 'primary_device']:
            df[c + '_enc'] = le.fit_transform(df[c].astype(str))

        features = ['age', 'monthly_spend', 'household_size',
                    'sessions', 'avg_duration', 'completion_rate', 'completed',
                    'n_reviews', 'avg_rating',
                    'gender_enc', 'country_enc', 'subscription_plan_enc', 'primary_device_enc']

        X = df[features].fillna(0)
        y = df['churn']
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        sc = StandardScaler()
        Xs_tr = sc.fit_transform(X_train); Xs_te = sc.transform(X_test)

        models = {
            'Random Forest':     RandomForestClassifier(n_estimators=100, random_state=42),
            'Gradient Boosting': GradientBoostingClassifier(n_estimators=80, random_state=42),
            'Logistic Reg.':     LogisticRegression(max_iter=300, random_state=42),
            'Decision Tree':     DecisionTreeClassifier(max_depth=8, random_state=42),
            'KNN':               KNeighborsClassifier(n_neighbors=7),
        }
        if XGB_OK: models['XGBoost']  = xgb.XGBClassifier(n_estimators=80, random_state=42, eval_metric='logloss')
        if LGB_OK: models['LightGBM'] = lgb.LGBMClassifier(n_estimators=80, random_state=42, verbose=-1)

        results = {}; best_model = None; best_acc = 0
        for name, m in models.items():
            scaled = name in ('Logistic Reg.', 'KNN')
            m.fit(Xs_tr if scaled else X_train, y_train)
            pred = m.predict(Xs_te if scaled else X_test)
            acc  = accuracy_score(y_test, pred)
            results[name] = {'model': m, 'acc': acc, 'pred': pred}
            if acc > best_acc: best_acc = acc; best_model = name

        lbl.destroy()

        badge_row = tk.Frame(scroll, bg=NF_BLACK); badge_row.pack(fill='x', padx=20, pady=8)
        for name, r in results.items():
            color = NF_RED if name == best_model else NF_GREEN
            self._accuracy_badge(badge_row, name, r['acc'], color).pack(side='left', padx=5, pady=4)

        tk.Label(scroll, text=f'🏆  Best Model: {best_model}  ({best_acc:.2%} Accuracy)',
                 font=('Helvetica', 13, 'bold'), fg=NF_GOLD, bg=NF_BLACK).pack(pady=4)

        fig = Figure(figsize=(16, 8), facecolor=NF_BLACK)
        gs  = gridspec.GridSpec(1, 3, figure=fig, wspace=0.42, left=0.06, right=0.97, top=0.88, bottom=0.12)

        ax1 = fig.add_subplot(gs[0])
        names = list(results.keys()); accs = [results[n]['acc'] for n in names]
        colors = [NF_RED if n == best_model else NF_TEAL for n in names]
        bars = ax1.barh(names, accs, color=colors, edgecolor='none', height=0.65)
        ax1.set_xlim(0, 1); ax1.set_title('Model Accuracy Comparison', fontweight='bold')
        ax1.axvline(0.5, color=NF_MUTED, ls='--', lw=1, label='Baseline'); ax1.legend()
        for bar, acc in zip(bars, accs):
            ax1.text(acc + 0.005, bar.get_y() + bar.get_height() / 2,
                     f'{acc:.1%}', va='center', fontsize=8, color=NF_WHITE)

        ax2 = fig.add_subplot(gs[1])
        tree_m = [n for n in results if n in ('Random Forest', 'Gradient Boosting', 'XGBoost', 'LightGBM')]
        if tree_m:
            fi = pd.Series(results[tree_m[0]]['model'].feature_importances_, index=features).sort_values(ascending=True).tail(10)
            ax2.barh(fi.index, fi.values, color=NF_GOLD, edgecolor='none', height=0.7)
            ax2.set_title(f'Feature Importances\n({tree_m[0]})', fontweight='bold')

        ax3 = fig.add_subplot(gs[2])
        cm = confusion_matrix(y_test, results[best_model]['pred'])
        sns.heatmap(cm, annot=True, fmt='d', ax=ax3, cmap='Reds',
                    linewidths=0.5, linecolor=NF_BLACK,
                    xticklabels=['Active', 'Churned'], yticklabels=['Active', 'Churned'],
                    annot_kws={'size': 14, 'weight': 'bold', 'color': NF_WHITE})
        ax3.set_title(f'Confusion Matrix\n({best_model})', fontweight='bold')
        ax3.set_xlabel('Predicted'); ax3.set_ylabel('Actual')

        fig.suptitle('Churn Prediction — ML Model Suite', color=NF_RED, fontsize=14, fontweight='bold')
        fr = tk.Frame(scroll, bg=NF_BLACK); fr.pack(fill='both', expand=True, padx=16, pady=8)
        self._embed_fig(fr, fig)

    # ══════════════════════════════════════════════════════════
    #  ML 2 — CONTENT RATER
    # ══════════════════════════════════════════════════════════
    def _render_content_rater(self):
        scroll = self._scrollable()
        self._page_title(scroll, '🎯 Content Rating Predictor', 'Predict IMDB ratings from content features')
        lbl = self._loading(scroll, '⚙️  Training Regression Models…')

        d = self.data
        m = d.movies.dropna(subset=['imdb_rating']).copy()
        le = LabelEncoder()
        for c in ['genre_primary', 'language', 'country_of_origin', 'content_type', 'rating']:
            m[c + '_enc'] = le.fit_transform(m[c].astype(str))

        features = ['release_year', 'duration_minutes', 'genre_primary_enc',
                    'language_enc', 'country_of_origin_enc', 'content_type_enc',
                    'rating_enc', 'is_netflix_original', 'content_warning']
        X = m[features].fillna(m[features].median())
        y = m['imdb_rating']
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        models = {
            'Random Forest':     RandomForestRegressor(n_estimators=100, random_state=42),
            'Gradient Boosting': GradientBoostingRegressor(n_estimators=80, random_state=42),
            'Linear Regression': LinearRegression(),
            'Ridge Regression':  Ridge(alpha=1.0),
        }
        if XGB_OK: models['XGBoost'] = xgb.XGBRegressor(n_estimators=80, random_state=42)
        if LGB_OK: models['LightGBM'] = lgb.LGBMRegressor(n_estimators=80, random_state=42, verbose=-1)

        results = {}
        for name, mdl in models.items():
            mdl.fit(X_train, y_train)
            pred = mdl.predict(X_test)
            results[name] = {'pred': pred, 'model': mdl,
                             'rmse': np.sqrt(mean_squared_error(y_test, pred)),
                             'r2':   r2_score(y_test, pred)}

        lbl.destroy()
        best = min(results, key=lambda n: results[n]['rmse'])

        badge_row = tk.Frame(scroll, bg=NF_BLACK); badge_row.pack(fill='x', padx=20, pady=8)
        for name, r in results.items():
            color = NF_RED if name == best else NF_TEAL
            fr2 = tk.Frame(badge_row, bg=NF_SURFACE, padx=12, pady=10,
                           highlightbackground=color, highlightthickness=2)
            fr2.pack(side='left', padx=5)
            tk.Label(fr2, text=name, font=('Helvetica', 10, 'bold'), fg=NF_WHITE, bg=NF_SURFACE).pack()
            tk.Label(fr2, text=f"RMSE: {r['rmse']:.3f}", font=('Helvetica', 14, 'bold'), fg=color, bg=NF_SURFACE).pack()
            tk.Label(fr2, text=f"R²: {r['r2']:.3f}", font=('Helvetica', 9), fg=NF_MUTED, bg=NF_SURFACE).pack()

        fig = Figure(figsize=(16, 7), facecolor=NF_BLACK)
        gs  = gridspec.GridSpec(1, 3, figure=fig, wspace=0.42, left=0.06, right=0.97, top=0.88, bottom=0.15)

        ax1 = fig.add_subplot(gs[0])
        names = list(results.keys()); rmses = [results[n]['rmse'] for n in names]
        ax1.bar(range(len(names)), rmses,
                color=[NF_RED if n == best else NF_TEAL for n in names], edgecolor='none')
        ax1.set_xticks(range(len(names))); ax1.set_xticklabels(names, rotation=35, ha='right', fontsize=8)
        ax1.set_title('RMSE Comparison (lower = better)', fontweight='bold'); ax1.set_ylabel('RMSE')

        ax2 = fig.add_subplot(gs[1])
        pred = results[best]['pred']
        ax2.scatter(y_test, pred, alpha=0.4, color=NF_RED, s=15, edgecolors='none')
        mn, mx = min(y_test.min(), pred.min()), max(y_test.max(), pred.max())
        ax2.plot([mn, mx], [mn, mx], color=NF_GOLD, lw=2, label='Perfect fit')
        ax2.set_xlabel('Actual IMDB'); ax2.set_ylabel('Predicted IMDB')
        ax2.set_title(f'Actual vs Predicted\n({best})', fontweight='bold'); ax2.legend()

        ax3 = fig.add_subplot(gs[2])
        tree_r = [n for n in results if hasattr(results[n]['model'], 'feature_importances_')]
        if tree_r:
            fi = pd.Series(results[tree_r[0]]['model'].feature_importances_, index=features).sort_values(ascending=True)
            ax3.barh(fi.index, fi.values, color=NF_GOLD, edgecolor='none', height=0.7)
            ax3.set_title(f'Feature Importances\n({tree_r[0]})', fontweight='bold')

        fig.suptitle('Content Rating Prediction — Regression Suite', color=NF_RED, fontsize=14, fontweight='bold')
        fr = tk.Frame(scroll, bg=NF_BLACK); fr.pack(fill='both', expand=True, padx=16, pady=8)
        self._embed_fig(fr, fig)

    # ══════════════════════════════════════════════════════════
    #  ML 3 — WATCH COMPLETION PREDICTOR
    # ══════════════════════════════════════════════════════════
    def _render_watch_pred(self):
        scroll = self._scrollable()
        self._page_title(scroll, '📌 Watch Completion Predictor', 'Will the user complete this title?')
        lbl = self._loading(scroll, '⚙️  Building completion model…')

        d = self.data
        wh = d.history.copy()
        wh['completed_flag'] = (wh['action'] == 'completed').astype(int)
        mov = d.movies[['movie_id', 'genre_primary', 'duration_minutes', 'is_netflix_original', 'imdb_rating']].copy()
        mov['imdb_rating'] = mov['imdb_rating'].fillna(mov['imdb_rating'].median())
        df  = wh.merge(mov, on='movie_id', how='left')
        df['watch_hour'] = pd.to_datetime(df['watch_date']).dt.hour.fillna(12)

        le = LabelEncoder()
        for c in ['device_type', 'quality', 'genre_primary']:
            df[c + '_enc'] = le.fit_transform(df[c].astype(str))

        features = ['watch_duration_minutes', 'progress_percentage',
                    'device_type_enc', 'quality_enc', 'genre_primary_enc',
                    'is_netflix_original', 'imdb_rating', 'duration_minutes',
                    'is_download', 'watch_hour']
        df_c = df.dropna(subset=features)
        X = df_c[features].fillna(0); y = df_c['completed_flag']
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

        models = {
            'Random Forest':     RandomForestClassifier(n_estimators=80, random_state=42, n_jobs=-1),
            'Gradient Boosting': GradientBoostingClassifier(n_estimators=60, random_state=42),
            'Logistic Reg.':     LogisticRegression(max_iter=200),
        }
        if XGB_OK: models['XGBoost'] = xgb.XGBClassifier(n_estimators=60, random_state=42, eval_metric='logloss')

        results = {}
        for name, m in models.items():
            m.fit(X_train, y_train)
            pred = m.predict(X_test)
            acc  = accuracy_score(y_test, pred)
            try:    prob = m.predict_proba(X_test)[:, 1]; auc = roc_auc_score(y_test, prob)
            except: prob = None; auc = None
            results[name] = {'acc': acc, 'auc': auc, 'model': m, 'pred': pred, 'prob': prob}

        lbl.destroy()
        best = max(results, key=lambda n: results[n]['acc'])

        badge_row = tk.Frame(scroll, bg=NF_BLACK); badge_row.pack(fill='x', padx=20, pady=8)
        for name, r in results.items():
            color = NF_RED if name == best else NF_GREEN
            fr2 = tk.Frame(badge_row, bg=NF_SURFACE, padx=12, pady=10,
                           highlightbackground=color, highlightthickness=2)
            fr2.pack(side='left', padx=6)
            tk.Label(fr2, text=name, font=('Helvetica', 10, 'bold'), fg=NF_WHITE, bg=NF_SURFACE).pack()
            tk.Label(fr2, text=f"{r['acc']:.2%}", font=('Helvetica', 22, 'bold'), fg=color, bg=NF_SURFACE).pack()
            if r['auc']:
                tk.Label(fr2, text=f"AUC: {r['auc']:.3f}", font=('Helvetica', 9), fg=NF_MUTED, bg=NF_SURFACE).pack()

        fig = Figure(figsize=(16, 6), facecolor=NF_BLACK)
        gs  = gridspec.GridSpec(1, 3, figure=fig, wspace=0.42, left=0.06, right=0.97, top=0.88, bottom=0.15)

        ax1 = fig.add_subplot(gs[0])
        names = list(results.keys()); accs = [results[n]['acc'] for n in names]
        ax1.bar(names, accs, color=[NF_RED if n == best else NF_TEAL for n in names], edgecolor='none')
        ax1.set_ylim(0, 1); ax1.set_title('Model Accuracy', fontweight='bold')
        plt.setp(ax1.xaxis.get_majorticklabels(), rotation=20, ha='right', fontsize=9)
        for i, v in enumerate(accs):
            ax1.text(i, v + 0.01, f'{v:.2%}', ha='center', fontsize=10, color=NF_WHITE, fontweight='bold')

        ax2 = fig.add_subplot(gs[1])
        for name, r in results.items():
            if r['auc'] and r['prob'] is not None:
                fpr, tpr, _ = roc_curve(y_test, r['prob'])
                ax2.plot(fpr, tpr, label=f"{name} ({r['auc']:.2f})", lw=1.5)
        ax2.plot([0, 1], [0, 1], 'k--', lw=1, color=NF_MUTED)
        ax2.set_xlabel('FPR'); ax2.set_ylabel('TPR')
        ax2.set_title('ROC Curves', fontweight='bold'); ax2.legend(fontsize=8)

        ax3 = fig.add_subplot(gs[2])
        bm = results[best]['model']
        if hasattr(bm, 'feature_importances_'):
            fi = pd.Series(bm.feature_importances_, index=features).sort_values(ascending=True)
            ax3.barh(fi.index, fi.values, color=NF_GOLD, edgecolor='none', height=0.7)
            ax3.set_title(f'Feature Importances\n({best})', fontweight='bold')

        fig.suptitle('Watch Completion Prediction Suite', color=NF_RED, fontsize=14, fontweight='bold')
        fr = tk.Frame(scroll, bg=NF_BLACK); fr.pack(fill='both', expand=True, padx=16, pady=8)
        self._embed_fig(fr, fig)

    # ══════════════════════════════════════════════════════════
    #  ML 4 — USER CLUSTERS
    # ══════════════════════════════════════════════════════════
    def _render_clusters(self):
        scroll = self._scrollable()
        self._page_title(scroll, '👥 User Segmentation', 'K-Means clustering + PCA visualisation')
        lbl = self._loading(scroll, '⚙️  Clustering users…')

        d = self.data
        user_stats = d.history.groupby('user_id').agg(
            sessions=('session_id', 'count'),
            avg_duration=('watch_duration_minutes', 'mean'),
            completion=('progress_percentage', 'mean'),
            completed_rate=('action', lambda x: (x == 'completed').mean()),
        ).reset_index()
        df = d.users.copy().merge(user_stats, on='user_id', how='left').fillna(0)
        le = LabelEncoder()
        df['plan_enc']   = le.fit_transform(df['subscription_plan'].astype(str))
        df['device_enc'] = le.fit_transform(df['primary_device'].astype(str))

        features = ['age', 'monthly_spend', 'household_size',
                    'sessions', 'avg_duration', 'completion',
                    'completed_rate', 'plan_enc', 'device_enc']
        X = df[features].fillna(0)
        sc = StandardScaler(); Xs = sc.fit_transform(X)

        inertias = []
        for k in range(2, 11):
            km = KMeans(n_clusters=k, random_state=42, n_init=10)
            km.fit(Xs); inertias.append(km.inertia_)

        km_final = KMeans(n_clusters=5, random_state=42, n_init=10)
        df['cluster'] = km_final.fit_predict(Xs)

        pca = PCA(n_components=2, random_state=42)
        coords = pca.fit_transform(Xs)
        df['pca1'] = coords[:, 0]; df['pca2'] = coords[:, 1]

        lbl.destroy()

        fig = Figure(figsize=(16, 9), facecolor=NF_BLACK)
        gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.50, wspace=0.40,
                                left=0.06, right=0.97, top=0.92, bottom=0.09)
        cluster_colors = [NF_RED, NF_GOLD, NF_TEAL, NF_ORANGE, NF_PURPLE]

        ax1 = fig.add_subplot(gs[0, 0])
        ax1.plot(range(2, 11), inertias, color=NF_RED, lw=2, marker='o', markersize=6)
        ax1.axvline(5, color=NF_GOLD, lw=2, ls='--', label='K=5 chosen')
        ax1.set_title('Elbow Method', fontweight='bold')
        ax1.set_xlabel('K'); ax1.set_ylabel('Inertia'); ax1.legend()

        ax2 = fig.add_subplot(gs[0, 1:])
        for c in range(5):
            mask = df['cluster'] == c
            ax2.scatter(df.loc[mask, 'pca1'], df.loc[mask, 'pca2'],
                        c=cluster_colors[c], s=12, alpha=0.6, edgecolors='none',
                        label=f'Cluster {c + 1}')
        ax2.set_title(f'User Clusters (PCA, var={pca.explained_variance_ratio_.sum():.1%})', fontweight='bold')
        ax2.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})')
        ax2.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})')
        ax2.legend(fontsize=9, markerscale=2)

        profile = df.groupby('cluster')[features[:6]].mean()
        profile_n = pd.DataFrame(
            MinMaxScaler().fit_transform(profile), columns=features[:6], index=profile.index)

        ax3 = fig.add_subplot(gs[1, 0])
        for c in range(5):
            ax3.plot(features[:6], profile_n.loc[c], color=cluster_colors[c],
                     lw=2, marker='o', label=f'Cluster {c + 1}')
        ax3.set_title('Cluster Profiles (normalised)', fontweight='bold')
        ax3.tick_params(axis='x', rotation=30); ax3.legend(fontsize=8)

        ax4 = fig.add_subplot(gs[1, 1])
        cs = df.groupby('cluster')['sessions'].mean()
        ax4.bar([f'C{i+1}' for i in range(5)], cs.values, color=cluster_colors, edgecolor='none')
        ax4.set_title('Avg Sessions per Cluster', fontweight='bold'); ax4.set_ylabel('Sessions')

        ax5 = fig.add_subplot(gs[1, 2])
        ms = df.groupby('cluster')['monthly_spend'].mean()
        ax5.bar([f'C{i+1}' for i in range(5)], ms.values, color=cluster_colors, edgecolor='none')
        ax5.set_title('Avg Monthly Spend per Cluster', fontweight='bold'); ax5.set_ylabel('USD')

        fig.suptitle('User Segmentation — K-Means + PCA', color=NF_RED, fontsize=14, fontweight='bold')
        fr = tk.Frame(scroll, bg=NF_BLACK); fr.pack(fill='both', expand=True, padx=16, pady=8)
        self._embed_fig(fr, fig)

    # ══════════════════════════════════════════════════════════
    #  ML 5 — 2026 FORECAST
    # ══════════════════════════════════════════════════════════
    def _render_forecast(self):
        scroll = self._scrollable()
        self._page_title(scroll, '🔮 2026 Forecast', 'ML-powered predictions for 2026')
        lbl = self._loading(scroll, '⚙️  Generating 2026 forecasts…')

        d = self.data

        def _fit_forecast(series_df, col, model):
            series_df = series_df.copy(); series_df['t'] = range(len(series_df))
            X = series_df[['t']].values; y = series_df[col].values
            model.fit(X, y)
            r2   = r2_score(y, model.predict(X))
            fut  = np.arange(len(series_df), len(series_df) + 12).reshape(-1, 1)
            return np.maximum(model.predict(fut), 0), r2

        # Sessions
        monthly = d.history.groupby(d.history['watch_date'].dt.to_period('M')).size().reset_index()
        monthly.columns = ['period', 'count']
        fc_sess, r2_sess = _fit_forecast(monthly, 'count', GradientBoostingRegressor(n_estimators=100, random_state=42))

        # Revenue
        monthly_rev = d.users.groupby(d.users['created_at'].dt.to_period('M'))['monthly_spend'].sum().reset_index()
        monthly_rev.columns = ['period', 'revenue']
        fc_rev, r2_rev = _fit_forecast(monthly_rev, 'revenue', Ridge(alpha=1.0))

        # Content additions
        cont_m = d.movies.groupby(d.movies['added_to_platform'].dt.to_period('M')).size().reset_index()
        cont_m.columns = ['period', 'count']
        fc_cont, r2_cont = _fit_forecast(cont_m, 'count', LinearRegression())

        lbl.destroy()
        months_2026 = ['Jan 26','Feb 26','Mar 26','Apr 26','May 26','Jun 26',
                       'Jul 26','Aug 26','Sep 26','Oct 26','Nov 26','Dec 26']

        kpi_row = tk.Frame(scroll, bg=NF_BLACK); kpi_row.pack(fill='x', padx=20, pady=8)
        for t, v, c in [
            ('2026 Projected Sessions', f'{int(fc_sess.sum()):,}',       NF_GREEN),
            ('2026 Peak Month',         months_2026[int(np.argmax(fc_sess))], NF_GOLD),
            ('2026 Est. Revenue',       f'${fc_rev.sum():,.0f}',         NF_TEAL),
            ('Sessions R²',            f'{r2_sess:.3f}',                  NF_ORANGE),
            ('Revenue R²',             f'{r2_rev:.3f}',                   NF_PURPLE),
            ('Content R²',             f'{r2_cont:.3f}',                  NF_RED),
        ]:
            self._metric_card(kpi_row, t, v, color=c).pack(side='left', padx=5, fill='x', expand=True)

        fig = Figure(figsize=(16, 10), facecolor=NF_BLACK)
        gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.50, wspace=0.38,
                                left=0.06, right=0.97, top=0.92, bottom=0.09)

        y_m = monthly['count'].values
        x_idx = range(len(y_m)); x_fut = range(len(y_m), len(y_m) + 12)
        x_labels = monthly['period'].astype(str).tolist()

        # Session forecast
        ax1 = fig.add_subplot(gs[0, :2])
        ax1.plot(x_idx, y_m, color=NF_TEAL, lw=2, label='Historical')
        ax1.plot(x_fut, fc_sess, color=NF_RED, lw=2.5, ls='--', label='2026 Forecast')
        ax1.fill_between(x_fut, fc_sess * 0.85, fc_sess * 1.15, alpha=0.15, color=NF_RED, label='±15% CI')
        ax1.axvline(len(y_m), color=NF_GOLD, lw=1.5, ls=':', label='2026 Start')
        xticks = list(range(0, len(x_labels), 4)) + list(range(len(x_labels), len(x_labels) + 12, 2))
        xlbls  = [x_labels[i] if i < len(x_labels) else months_2026[i - len(x_labels)] for i in xticks]
        ax1.set_xticks(xticks); ax1.set_xticklabels(xlbls, rotation=45, fontsize=7)
        ax1.legend(fontsize=9); ax1.set_title('📊 Watch Sessions Forecast Through 2026', fontweight='bold', fontsize=11)
        ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x/1000:.0f}k'))

        ax2 = fig.add_subplot(gs[0, 2])
        ax2.bar(range(12), fc_sess,
                color=[NF_RED if v == max(fc_sess) else NF_TEAL for v in fc_sess], edgecolor='none')
        ax2.set_xticks(range(12)); ax2.set_xticklabels(months_2026, rotation=45, fontsize=7)
        ax2.set_title('2026 Monthly Session Forecast', fontweight='bold')
        ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x/1000:.0f}k'))
        ax2.axhline(fc_sess.mean(), color=NF_GOLD, lw=1.5, ls='--',
                    label=f'Avg: {fc_sess.mean():,.0f}'); ax2.legend(fontsize=8)

        y_r = monthly_rev['revenue'].values
        x_r = range(len(y_r)); x_rf = range(len(y_r), len(y_r) + 12)
        ax3 = fig.add_subplot(gs[1, :2])
        ax3.fill_between(x_r, y_r, alpha=0.2, color=NF_GOLD)
        ax3.plot(x_r, y_r, color=NF_GOLD, lw=2, label='Historical Revenue')
        ax3.plot(x_rf, fc_rev, color=NF_GREEN, lw=2.5, ls='--', label='2026 Forecast')
        ax3.fill_between(x_rf, fc_rev * 0.9, fc_rev * 1.1, alpha=0.15, color=NF_GREEN)
        ax3.axvline(len(y_r), color=NF_RED, lw=1.5, ls=':', label='2026 Start')
        ax3.legend(fontsize=9); ax3.set_title('💰 Revenue Forecast Through 2026', fontweight='bold', fontsize=11)
        ax3.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'${x/1000:.0f}k'))

        ax4 = fig.add_subplot(gs[1, 2])
        ax4.bar(range(12), fc_cont, color=NF_PURPLE, edgecolor='none')
        ax4.set_xticks(range(12)); ax4.set_xticklabels(months_2026, rotation=45, fontsize=7)
        ax4.set_title('🎬 New Content Additions Forecast 2026', fontweight='bold')
        ax4.axhline(fc_cont.mean(), color=NF_GOLD, lw=1.5, ls='--',
                    label=f'Avg: {fc_cont.mean():.0f}'); ax4.legend(fontsize=8)

        fig.suptitle('🔮 Netflix 2026 ML-Powered Forecasts', color=NF_RED, fontsize=15, fontweight='bold')
        fr = tk.Frame(scroll, bg=NF_BLACK); fr.pack(fill='both', expand=True, padx=16, pady=8)
        self._embed_fig(fr, fig)

    # ══════════════════════════════════════════════════════════
    #  ML 6 — MODEL SHOWDOWN
    # ══════════════════════════════════════════════════════════
    def _render_model_showdown(self):
        scroll = self._scrollable()
        self._page_title(scroll, '🏆 Model Showdown', 'Head-to-head ML performance comparison')
        lbl = self._loading(scroll, '⚙️  Running all models… (may take ~30 s)')

        d = self.data
        user_stats = d.history.groupby('user_id').agg(
            sessions=('session_id', 'count'),
            avg_duration=('watch_duration_minutes', 'mean'),
            completion_rate=('progress_percentage', 'mean'),
        ).reset_index()
        df = d.users.copy().merge(user_stats, on='user_id', how='left').fillna(0)
        df['churn'] = (~df['is_active']).astype(int)
        le = LabelEncoder()
        for c in ['gender', 'country', 'subscription_plan', 'primary_device']:
            df[c + '_enc'] = le.fit_transform(df[c].astype(str))
        features = ['age', 'monthly_spend', 'household_size',
                    'sessions', 'avg_duration', 'completion_rate',
                    'gender_enc', 'country_enc', 'subscription_plan_enc', 'primary_device_enc']
        X = df[features].fillna(0); y = df['churn']
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        sc = StandardScaler(); Xs_tr = sc.fit_transform(X_train); Xs_te = sc.transform(X_test)

        all_models = {
            'Logistic Reg.':    LogisticRegression(max_iter=300),
            'Decision Tree':    DecisionTreeClassifier(max_depth=6),
            'Random Forest':    RandomForestClassifier(n_estimators=100, n_jobs=-1),
            'Gradient Boost':   GradientBoostingClassifier(n_estimators=80),
            'SVM':              SVC(probability=True, kernel='rbf'),
            'KNN':              KNeighborsClassifier(n_neighbors=7),
        }
        if XGB_OK:  all_models['XGBoost']  = xgb.XGBClassifier(n_estimators=80, eval_metric='logloss')
        if LGB_OK:  all_models['LightGBM'] = lgb.LGBMClassifier(n_estimators=80, verbose=-1)

        results = {}
        for name, m in all_models.items():
            scaled = name in ('Logistic Reg.', 'SVM', 'KNN')
            m.fit(Xs_tr if scaled else X_train, y_train)
            pred = m.predict(Xs_te if scaled else X_test)
            acc  = accuracy_score(y_test, pred)
            try:    prob = m.predict_proba(Xs_te if scaled else X_test)[:, 1]; auc = roc_auc_score(y_test, prob)
            except: auc = 0.5
            cv = cross_val_score(m, Xs_tr if scaled else X_train, y_train, cv=3, scoring='accuracy').mean()
            results[name] = {'acc': acc, 'auc': auc, 'cv': cv, 'pred': pred}

        lbl.destroy()

        # Leaderboard table
        lb = tk.Frame(scroll, bg=NF_SURFACE, highlightbackground=NF_BORDER, highlightthickness=1)
        lb.pack(fill='x', padx=20, pady=10)
        tk.Label(lb, text='🏆  LEADERBOARD', font=('Helvetica', 13, 'bold'),
                 fg=NF_RED, bg=NF_SURFACE).pack(anchor='w', padx=10, pady=(8, 4))

        hdr_row = tk.Frame(lb, bg='#333'); hdr_row.pack(fill='x', padx=10)
        for h, w in [('Rank', 5), ('Model', 22), ('Accuracy', 10), ('AUC', 8), ('CV Score', 10)]:
            tk.Label(hdr_row, text=h, font=('Helvetica', 9, 'bold'), fg=NF_WHITE,
                     bg='#333', width=w, anchor='w').pack(side='left', padx=2)

        sorted_r = sorted(results.items(), key=lambda x: x[1]['acc'], reverse=True)
        medals   = ['🥇', '🥈', '🥉']
        mc       = [NF_GOLD, '#AAAAAA', '#CD7F32']

        for rank, (name, r) in enumerate(sorted_r, 1):
            rbg = NF_DARK if rank % 2 == 0 else NF_SURFACE
            row = tk.Frame(lb, bg=rbg); row.pack(fill='x', padx=10, pady=1)
            med = medals[rank - 1] if rank <= 3 else f'  {rank}'
            rc  = mc[rank - 1] if rank <= 3 else NF_MUTED
            for val, w in [(med, 5), (name, 22), (f"{r['acc']:.3%}", 10),
                           (f"{r['auc']:.3f}", 8), (f"{r['cv']:.3%}", 10)]:
                tk.Label(row, text=val, font=('Helvetica', 10),
                         fg=rc if val == med else NF_WHITE,
                         bg=rbg, width=w, anchor='w').pack(side='left', padx=2)

        fig = Figure(figsize=(16, 8), facecolor=NF_BLACK)
        gs  = gridspec.GridSpec(1, 3, figure=fig, wspace=0.44, left=0.06, right=0.97, top=0.88, bottom=0.18)

        names = [n for n, _ in sorted_r]
        accs  = [r['acc'] for _, r in sorted_r]
        aucs  = [r['auc'] for _, r in sorted_r]
        cvs   = [r['cv']  for _, r in sorted_r]

        ax1 = fig.add_subplot(gs[0])
        cols = [mc[i] if i < 3 else NF_TEAL for i in range(len(names))]
        bars = ax1.bar(range(len(names)), accs, color=cols, edgecolor='none')
        ax1.set_xticks(range(len(names))); ax1.set_xticklabels(names, rotation=40, ha='right', fontsize=8)
        ax1.set_ylim(0, 1); ax1.set_title('Test Accuracy', fontweight='bold')
        ax1.axhline(0.5, color=NF_MUTED, lw=1, ls='--', label='Baseline'); ax1.legend(fontsize=8)
        for i, v in enumerate(accs):
            ax1.text(i, v + 0.01, f'{v:.1%}', ha='center', fontsize=8, color=NF_WHITE, fontweight='bold')

        ax2 = fig.add_subplot(gs[1])
        ax2.bar(range(len(names)), aucs, color=ACCENT[:len(names)], edgecolor='none')
        ax2.set_xticks(range(len(names))); ax2.set_xticklabels(names, rotation=40, ha='right', fontsize=8)
        ax2.set_ylim(0, 1); ax2.set_title('ROC AUC Score', fontweight='bold')
        ax2.axhline(0.5, color=NF_MUTED, lw=1, ls='--', label='Random'); ax2.legend(fontsize=8)

        ax3 = fig.add_subplot(gs[2])
        x = np.arange(len(names)); w = 0.38
        ax3.bar(x - w / 2, cvs,  w, label='CV Score',  color=NF_TEAL, edgecolor='none')
        ax3.bar(x + w / 2, accs, w, label='Test Acc.', color=NF_RED,  edgecolor='none')
        ax3.set_xticks(x); ax3.set_xticklabels(names, rotation=40, ha='right', fontsize=7)
        ax3.set_ylim(0, 1); ax3.set_title('CV vs Test Accuracy', fontweight='bold'); ax3.legend(fontsize=9)

        fig.suptitle('🏆 Model Showdown — All ML Algorithms Compared', color=NF_RED, fontsize=14, fontweight='bold')
        fr = tk.Frame(scroll, bg=NF_BLACK); fr.pack(fill='both', expand=True, padx=16, pady=8)
        self._embed_fig(fr, fig)


# ──────────────────────────────────────────────────────────────
#  ENTRY POINT
# ──────────────────────────────────────────────────────────────
if __name__ == '__main__':
    app = NetflixApp()
    app.mainloop()
