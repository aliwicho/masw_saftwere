"""Independent desktop MASW workbench (PyQt6); Jupyter is not required."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PyQt6 import QtCore, QtWidgets
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from scipy.signal import butter, sosfiltfilt

from maswavespy import wavefield
from maswavespy import inversion as masw_inversion
from dispersion_transforms import compute_element_dc
from seisimager_rst import read_rst, write_rst
from seg2_io import read_seg2
from bounded_inversion import forward_fdma
from vs_section import build_vs_section, build_vs_volume


class Plot(FigureCanvas):
    def __init__(self, parent=None):
        self.figure = Figure(figsize=(8, 5), dpi=100, tight_layout=True)
        super().__init__(self.figure)
        self.setParent(parent)
        self.ax = self.figure.add_subplot(111)

    def reset(self):
        self.figure.clear()
        self.ax = self.figure.add_subplot(111)


class InversionWorker(QtCore.QThread):
    finished_model = QtCore.pyqtSignal(object, object, int)
    failed = QtCore.pyqtSignal(str)
    def __init__(self, curve, initial, c_test, settings, site, profile):
        super().__init__(); self.curve=curve;self.initial=initial;self.c_test=c_test;self.settings=settings;self.site=site;self.profile=profile
    def run(self):
        try:
            f,c,lo,up=self.curve; wavelength=c/f;order=np.argsort(wavelength)
            inv=masw_inversion.InvertDC(self.site,self.profile,c[order],lo[order],up[order],wavelength[order])
            inv.mc_inversion(self.c_test,self.initial,self.settings)
            inv.within_boundaries(runs='all')
            count=len(inv.selected.get('beta',[]))
            if count:
                result=inv.median_profile(perc=True,q=[10,90],dataset='selected')
            else:
                result=None
            self.finished_model.emit(inv,result,count)
        except Exception as exc:self.failed.emit(f"{type(exc).__name__}: {exc}")

class MASWStudioDesktop(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("MASW Studio · Surface-wave workbench")
        self.resize(1450, 920)
        self.setMinimumSize(1100, 720)
        self.path = None
        self.stream = None
        self.report = None
        self.raw = None
        self.traces = None
        self.record = None
        self.element = None
        self.frequencies = np.array([], dtype=float)
        self.velocities = np.array([], dtype=float)
        self.lower = np.array([], dtype=float)
        self.upper = np.array([], dtype=float)
        self.pick_mode = False
        self.final_profile = None
        self.rst_curves = {}
        self.section_profiles = []
        self.status = self.statusBar()
        self.tabs = QtWidgets.QTabWidget()
        self.setCentralWidget(self.tabs)
        self._build_data_tab()
        self._build_trace_tab()
        self._build_dispersion_tab()
        self._build_curve_tab()
        self._build_inversion_tab()
        self._build_combine_section_tab()
        self._style()

    def _style(self):
        self.setStyleSheet("""
          QMainWindow,QWidget { background:#17212d; color:#e8eef5; font-size:13px; }
          QTabWidget::pane { border:1px solid #40546a; }
          QTabBar::tab { background:#243344; padding:10px 18px; margin:2px; }
          QTabBar::tab:selected { background:#326d91; }
          QPushButton { background:#315c78; border:1px solid #547993; padding:8px 12px; border-radius:4px; }
          QPushButton:hover { background:#3d779d; }
          QLineEdit,QDoubleSpinBox,QSpinBox,QComboBox,QTableWidget { background:#202e3d; border:1px solid #53687e; padding:5px; }
          QHeaderView::section { background:#293a4c; padding:5px; }
          QGroupBox { border:1px solid #40546a; margin-top:8px; padding:10px; }
          QGroupBox::title { subcontrol-origin:margin; left:10px; padding:0 5px; }
        """)

    def _build_data_tab(self):
        page = QtWidgets.QWidget(); layout = QtWidgets.QVBoxLayout(page)
        intro = QtWidgets.QLabel("افتح تسجيل SEG-2 بصيغته الأصلية (.dat / .sg2). يقرأ البرنامج هندسة الرأس ومعدل العينة، ويستبعد القنوات الفارغة مع إظهارها.")
        intro.setWordWrap(True); layout.addWidget(intro)
        row = QtWidgets.QHBoxLayout(); self.file_edit = QtWidgets.QLineEdit(); self.file_edit.setPlaceholderText("اختر ملف .dat أو .sg2")
        browse = QtWidgets.QPushButton("فتح ملف التسجيل…"); browse.clicked.connect(self.open_file)
        row.addWidget(self.file_edit, 1); row.addWidget(browse); layout.addLayout(row)
        grid = QtWidgets.QGridLayout(); self.site_edit = QtWidgets.QLineEdit("Site"); self.profile_edit = QtWidgets.QLineEdit()
        self.dx = self._spin(1, 0.001, 10000, 3); self.offset = self._spin(1, 0.001, 100000, 3)
        self.fs = self._spin(1000, 0.001, 1e7, 3); self.direction = QtWidgets.QComboBox(); self.direction.addItems(["forward", "reverse"])
        self.pick_min = self._spin(5, 0.01, 100000, 2)
        fields = [("Site",self.site_edit),("Profile / shot",self.profile_edit),("Geophone spacing (m)",self.dx),
                  ("Source offset (m)",self.offset),("Sample rate (Hz)",self.fs),("Direction",self.direction),("Minimum pick frequency (Hz)",self.pick_min)]
        for i,(label,widget) in enumerate(fields):
            grid.addWidget(QtWidgets.QLabel(label),i//2,(i%2)*2); grid.addWidget(widget,i//2,(i%2)*2+1)
        layout.addLayout(grid)
        self.header = QtWidgets.QPlainTextEdit(); self.header.setReadOnly(True); self.header.setMaximumHeight(170); layout.addWidget(self.header)
        go = QtWidgets.QPushButton("اعتماد الهندسة وعرض الترايس"); go.clicked.connect(self.build_record); layout.addWidget(go)
        layout.addStretch(); self.tabs.addTab(page,"1 · بيانات SEG-2")

    def _build_trace_tab(self):
        page = QtWidgets.QWidget(); outer = QtWidgets.QVBoxLayout(page)
        box = QtWidgets.QGroupBox("تحكم عرض الترايس (للعرض فقط)"); grid = QtWidgets.QGridLayout(box)
        self.gain = self._spin(1,0,1000,2); self.time_gain = self._spin(0,0,8,2); self.clip = self._spin(1,0.01,100,2)
        self.trace_style=QtWidgets.QComboBox(); self.trace_style.addItems(["Wiggle", "Wiggle + positive fill", "Variable density"])
        self.demean=QtWidgets.QCheckBox("Remove mean for display"); self.agc=QtWidgets.QCheckBox("AGC for display"); self.invert=QtWidgets.QCheckBox("Reverse polarity")
        for i,(lab,wid) in enumerate([("Gain",self.gain),("Time gain exponent",self.time_gain),("Clip",self.clip),("Display",self.trace_style)]):
            grid.addWidget(QtWidgets.QLabel(lab),i//2,(i%2)*2); grid.addWidget(wid,i//2,(i%2)*2+1)
        grid.addWidget(self.demean,2,0); grid.addWidget(self.agc,2,1); grid.addWidget(self.invert,2,2)
        redraw=QtWidgets.QPushButton("تحديث العرض"); redraw.clicked.connect(self.draw_traces); grid.addWidget(redraw,3,0,1,4)
        outer.addWidget(box); self.trace_plot=Plot(); outer.addWidget(self.trace_plot,1)
        proc=QtWidgets.QGroupBox("مرشحات على نسخة التحليل (تبطل المنحنى الملتقط الحالي)");pg=QtWidgets.QHBoxLayout(proc)
        self.highpass=self._spin(0,0,1e6,2);self.lowpass=self._spin(0,0,1e6,2)
        pg.addWidget(QtWidgets.QLabel("High-pass Hz (0=off)"));pg.addWidget(self.highpass);pg.addWidget(QtWidgets.QLabel("Low-pass Hz (0=off)"));pg.addWidget(self.lowpass)
        filt=QtWidgets.QPushButton("تطبيق المرشحات على البيانات");filt.clicked.connect(self.apply_filters);reset=QtWidgets.QPushButton("إعادة البيانات الأصلية");reset.clicked.connect(self.reset_processing);pg.addWidget(filt);pg.addWidget(reset)
        outer.addWidget(proc)
        self.tabs.addTab(page,"2 · الترايس")

    def _build_dispersion_tab(self):
        page=QtWidgets.QWidget(); outer=QtWidgets.QVBoxLayout(page)
        box=QtWidgets.QGroupBox("إعدادات صورة التشتت"); g=QtWidgets.QGridLayout(box)
        self.cmin=self._spin(80,1,10000,2); self.cmax=self._spin(1000,2,20000,2); self.cstep=self._spin(2,.1,500,2)
        self.fmin=self._spin(5,.01,10000,2); self.fmax=self._spin(100,.02,10000,2)
        self.tstart=self._spin(0,0,1e7,2); self.tend=self._spin(0,0,1e7,2); self.taper=self._spin(5,0,100,1)
        self.method=QtWidgets.QComboBox(); self.method.addItem("Phase shift (MASWavesPy)","phase_shift"); self.method.addItem("Amplitude beamformer (FDBF)","fdbf")
        controls=[("c min (m/s)",self.cmin),("c max (m/s)",self.cmax),("step (m/s)",self.cstep),("f min (Hz)",self.fmin),("f max (Hz)",self.fmax),("Window start (ms)",self.tstart),("Window end (ms, 0=end)",self.tend),("Taper (%)",self.taper),("Transform",self.method)]
        for i,(lab,wid) in enumerate(controls): g.addWidget(QtWidgets.QLabel(lab),i//3,(i%3)*2); g.addWidget(wid,i//3,(i%3)*2+1)
        row=QtWidgets.QHBoxLayout(); compute=QtWidgets.QPushButton("احسب صورة التشتت"); compute.clicked.connect(self.compute_dispersion)
        self.pick_btn=QtWidgets.QPushButton("ابدأ الالتقاط بالنقر"); self.pick_btn.setCheckable(True); self.pick_btn.toggled.connect(self.set_pick_mode)
        clear=QtWidgets.QPushButton("مسح نقاط الالتقاط"); clear.clicked.connect(self.clear_picks)
        row.addWidget(compute);row.addWidget(self.pick_btn);row.addWidget(clear);g.addLayout(row,4,0,1,6)
        outer.addWidget(box); self.disp_plot=Plot(); outer.addWidget(self.disp_plot,1)
        self.tabs.addTab(page,"3 · صورة التشتت والالتقاط")
        self.disp_plot.mpl_connect("button_press_event",self.on_dispersion_click)

    def _build_curve_tab(self):
        page=QtWidgets.QWidget(); outer=QtWidgets.QVBoxLayout(page)
        note=QtWidgets.QLabel("راجع النقاط يدويًا، احذف الصفوف الزائدة أو عدّل القيم مباشرة. استخدم قص التردد قبل التصدير. RST مخصص لتبادل منحنى تشتت واحد مع WaveEq.")
        note.setWordWrap(True);outer.addWidget(note)
        row=QtWidgets.QHBoxLayout(); self.cut_min=self._spin(0,0,10000,2);self.cut_max=self._spin(10000,0,10000,2)
        row.addWidget(QtWidgets.QLabel("Keep from Hz"));row.addWidget(self.cut_min);row.addWidget(QtWidgets.QLabel("to"));row.addWidget(self.cut_max)
        cut=QtWidgets.QPushButton("قص أطراف المنحنى");cut.clicked.connect(self.cut_curve);remove=QtWidgets.QPushButton("حذف الصف المحدد");remove.clicked.connect(self.remove_curve_row)
        row.addWidget(cut);row.addWidget(remove);outer.addLayout(row)
        self.curve_table=QtWidgets.QTableWidget(0,4);self.curve_table.setHorizontalHeaderLabels(["Frequency (Hz)","Phase velocity (m/s)","Lower (m/s)","Upper (m/s)"])
        self.curve_table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Stretch);self.curve_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows);outer.addWidget(self.curve_table,1)
        buttons=QtWidgets.QHBoxLayout(); add=QtWidgets.QPushButton("إضافة نقطة يدوية");add.clicked.connect(self.add_curve_row)
        load=QtWidgets.QPushButton("استيراد CSV / RST…");load.clicked.connect(self.import_curve)
        savecsv=QtWidgets.QPushButton("حفظ CSV…");savecsv.clicked.connect(self.export_csv)
        saverst=QtWidgets.QPushButton("تصدير WaveEq RST…");saverst.clicked.connect(self.export_rst)
        for b in [add,load,savecsv,saverst]:buttons.addWidget(b)
        outer.addLayout(buttons);self.curve_plot=Plot();outer.addWidget(self.curve_plot,1)
        self.tabs.addTab(page,"4 · تحرير المنحنى والتصدير")

    def _build_inversion_tab(self):
        page=QtWidgets.QWidget();outer=QtWidgets.QVBoxLayout(page)
        intro=QtWidgets.QLabel("أنشئ نموذج بداية قابلًا للتعديل ثم شغّل عكس MASWavesPy Monte Carlo. قيم Vp والكثافة الابتدائية افتراضات؛ افحص عدد النماذج المقبولة وحدود عدم اليقين قبل اعتماد Vs.")
        intro.setWordWrap(True);outer.addWidget(intro)
        box=QtWidgets.QGroupBox("إعداد النموذج الابتدائي ومعلمات البحث");g=QtWidgets.QGridLayout(box)
        self.layer_count=QtWidgets.QSpinBox();self.layer_count.setRange(1,15);self.layer_count.setValue(3)
        self.model_depth=self._spin(15,0.1,5000,2);self.vs_factor=self._spin(1.1,.1,5,3);self.poisson=self._spin(.3,.01,.49,3);self.rho0=self._spin(1800,100,10000,1)
        self.n_unsat=QtWidgets.QSpinBox();self.n_unsat.setRange(0,16);self.n_unsat.setValue(4)
        self.alpha_sat=self._spin(1500,100,10000,1);self.reversals=QtWidgets.QSpinBox();self.reversals.setRange(0,15);self.reversals.setValue(1)
        self.inv_cmin=self._spin(50,1,10000,1);self.inv_cmax=self._spin(1200,2,20000,1);self.inv_step=self._spin(5,.1,500,2);self.inv_delta=self._spin(3,.1,500,2)
        self.mc_runs=QtWidgets.QSpinBox();self.mc_runs.setRange(1,100);self.mc_runs.setValue(3)
        self.mc_bs=QtWidgets.QSpinBox();self.mc_bs.setRange(1,100);self.mc_bs.setValue(5)
        self.mc_bh=QtWidgets.QSpinBox();self.mc_bh.setRange(1,100);self.mc_bh.setValue(10)
        self.mc_nmax=QtWidgets.QSpinBox();self.mc_nmax.setRange(10,1000000);self.mc_nmax.setValue(1000)
        controls=[("Finite layers",self.layer_count),("Depth (m)",self.model_depth),("Vs / phase velocity",self.vs_factor),("Poisson ratio",self.poisson),("Density (kg/m³)",self.rho0),("Unsaturated layers",self.n_unsat),("Saturated Vp (m/s)",self.alpha_sat),("Allowed reversals",self.reversals),("Trial c min",self.inv_cmin),("Trial c max",self.inv_cmax),("Trial c step",self.inv_step),("delta c",self.inv_delta),("MC runs",self.mc_runs),("bs",self.mc_bs),("bh",self.mc_bh),("N max",self.mc_nmax)]
        for i,(lab,wid) in enumerate(controls):g.addWidget(QtWidgets.QLabel(lab),i//4,(i%4)*2);g.addWidget(wid,i//4,(i%4)*2+1)
        actions=QtWidgets.QHBoxLayout();build=QtWidgets.QPushButton("بناء نموذج البداية");build.clicked.connect(self.generate_initial_model)
        forward=QtWidgets.QPushButton("فحص الاستجابة النظرية");forward.clicked.connect(self.forward_initial)
        self.run_inv_btn=QtWidgets.QPushButton("تشغيل العكس 1D");self.run_inv_btn.clicked.connect(self.run_inversion)
        save=QtWidgets.QPushButton("تصدير النموذج النهائي CSV…");save.clicked.connect(self.export_model)
        for b in [build,forward,self.run_inv_btn,save]:actions.addWidget(b)
        g.addLayout(actions,4,0,1,8);outer.addWidget(box)
        self.model_table=QtWidgets.QTableWidget(0,5);self.model_table.setHorizontalHeaderLabels(["Layer","h (m)","Vs (m/s)","Vp (m/s)","ρ (kg/m³)"]);self.model_table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Stretch);outer.addWidget(self.model_table,1)
        self.inv_plot=Plot();outer.addWidget(self.inv_plot,2);self.inv_note=QtWidgets.QLabel("لا يوجد نموذج عكسي بعد.");self.inv_note.setWordWrap(True);outer.addWidget(self.inv_note)
        self.tabs.addTab(page,"5 · نموذج البداية وعكس 1D")

    def _build_combine_section_tab(self):
        page=QtWidgets.QWidget();outer=QtWidgets.QVBoxLayout(page)
        self.combine_split=QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical);outer.addWidget(self.combine_split,1)
        upper=QtWidgets.QWidget();ul=QtWidgets.QVBoxLayout(upper)
        ul.addWidget(QtWidgets.QLabel("استورد منحنيات WaveEq RST. أدخل x للمحطة؛ لا تجمع منحنيات من مواقع مختلفة. خيار No يعرضها منفصلة ولا ينشئ منحنى inversion مركبًا."))
        bar=QtWidgets.QHBoxLayout();load=QtWidgets.QPushButton("إضافة منحنيات RST…");load.clicked.connect(self.load_many_rst)
        self.avg_mode=QtWidgets.QComboBox();self.avg_mode.addItems(["Yes · average same frequency","No · show curves separately"])
        self.freq_tol=self._spin(.001,0,10,4);self.n_sigma=self._spin(1,0,10,2)
        bar.addWidget(load);bar.addWidget(QtWidgets.QLabel("Average?"));bar.addWidget(self.avg_mode);bar.addWidget(QtWidgets.QLabel("frequency tolerance Hz"));bar.addWidget(self.freq_tol);bar.addWidget(QtWidgets.QLabel("bounds ±σ"));bar.addWidget(self.n_sigma);ul.addLayout(bar)
        self.rst_table=QtWidgets.QTableWidget(0,3);self.rst_table.setHorizontalHeaderLabels(["WaveEq curve file","Station x (m)","Picks"]);self.rst_table.horizontalHeader().setSectionResizeMode(0,QtWidgets.QHeaderView.ResizeMode.Stretch);self.rst_table.horizontalHeader().setSectionResizeMode(1,QtWidgets.QHeaderView.ResizeMode.ResizeToContents);self.rst_table.horizontalHeader().setSectionResizeMode(2,QtWidgets.QHeaderView.ResizeMode.ResizeToContents);self.rst_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows);ul.addWidget(self.rst_table,1)
        actions=QtWidgets.QHBoxLayout();combine=QtWidgets.QPushButton("تطبيق الخيار على المحدد");combine.clicked.connect(self.combine_rst_selection)
        use_one=QtWidgets.QPushButton("استخدم المنحنى المحدد وحده لـ1D");use_one.clicked.connect(self.use_single_rst)
        actions.addWidget(combine);actions.addWidget(use_one);ul.addLayout(actions);self.combine_plot=Plot();ul.addWidget(self.combine_plot,1)
        self.combine_split.addWidget(upper)
        self.section_tabs=QtWidgets.QTabWidget();self.combine_split.addWidget(self.section_tabs)
        lower=QtWidgets.QWidget();ll=QtWidgets.QVBoxLayout(lower)
        ll.addWidget(QtWidgets.QLabel("أضف النماذج 1D المقبولة إلى إحداثيات المسح ثم ركّب مقطع Vs(x,z). هذا استيفاء بين النماذج، وليس عكسًا مشتركًا 2D."))
        sb=QtWidgets.QHBoxLayout();self.section_x=self._spin(0,-1e6,1e6,3);self.section_y=self._spin(0,-1e6,1e6,3);self.section_dx=self._spin(1,.05,1000,2);self.section_dz=self._spin(.25,.02,100,2);self.section_zmax=self._spin(10,.1,1000,2)
        for lab,w in [("x of model (m)",self.section_x),("y line (m)",self.section_y),("Δx (m)",self.section_dx),("Δz (m)",self.section_dz),("Maximum depth (m)",self.section_zmax)]:sb.addWidget(QtWidgets.QLabel(lab));sb.addWidget(w)
        add_model=QtWidgets.QPushButton("أضف النموذج 1D المقبول");add_model.clicked.connect(self.add_section_model);remove_model=QtWidgets.QPushButton("حذف المحطات المحددة");remove_model.clicked.connect(self.remove_section_models);make_section=QtWidgets.QPushButton("إنشاء مقطع 2D عند Y");make_section.clicked.connect(self.make_section);export_section=QtWidgets.QPushButton("تصدير شبكة CSV…");export_section.clicked.connect(self.export_section)
        import_model=QtWidgets.QPushButton("استيراد نموذج CSV…");import_model.clicked.connect(self.import_section_model)
        for b in [add_model,import_model,remove_model,make_section,export_section]:sb.addWidget(b)
        ll.addLayout(sb);self.line_y=QtWidgets.QComboBox();self.line_y.setToolTip("يعرض مقطع 2D لخط واحد فقط؛ استخدم صفحة 3D لدمج خطوط Y مختلفة.");ll.addWidget(self.line_y)
        self.section_table=QtWidgets.QTableWidget(0,5);self.section_table.setHorizontalHeaderLabels(["Profile","x (m)","y (m)","Interfaces","Depth (m)"]);self.section_table.horizontalHeader().setSectionResizeMode(0,QtWidgets.QHeaderView.ResizeMode.Stretch);ll.addWidget(self.section_table,1)
        self.section_plot=Plot();ll.addWidget(self.section_plot,2);self.section_tabs.addTab(lower,"2D profile section")
        vol=QtWidgets.QWidget();vl=QtWidgets.QVBoxLayout(vol);vl.addWidget(QtWidgets.QLabel("حجم Vs(x,y,z) مستوفى من نماذج 1D عند مواقع غير واقعة على خط مستقيم. هذا ليس عكسًا مشتركًا 3D؛ القيم خارج الغلاف المحدب للمحطات تترك فارغة."))
        vb=QtWidgets.QHBoxLayout();self.vol_dx=self._spin(1,.05,1000,2);self.vol_dy=self._spin(1,.05,1000,2);self.vol_dz=self._spin(.5,.02,100,2);self.vol_zmax=self._spin(10,.1,1000,2);self.vol_depth=self._spin(2,0,1000,2)
        for lab,w in [("Δx",self.vol_dx),("Δy",self.vol_dy),("Δz",self.vol_dz),("Maximum depth",self.vol_zmax),("Slice depth",self.vol_depth)]:vb.addWidget(QtWidgets.QLabel(lab));vb.addWidget(w)
        make_vol=QtWidgets.QPushButton("بناء حجم Vs 3D");make_vol.clicked.connect(self.make_volume);save_vol=QtWidgets.QPushButton("تصدير الحجم CSV…");save_vol.clicked.connect(self.export_volume);vb.addWidget(make_vol);vb.addWidget(save_vol);vl.addLayout(vb)
        self.volume_note=QtWidgets.QLabel("يلزم 3 مواقع x-y غير على استقامة واحدة على الأقل.");vl.addWidget(self.volume_note)
        self.volume_plot=Plot();vl.addWidget(self.volume_plot,1);self.vol_depth.valueChanged.connect(self.draw_volume_slice);self.section_tabs.addTab(vol,"3D interpolated volume")
        self.combine_split.setSizes([450,450])
        self.tabs.addTab(page,"6 · Combine و 2D")

    @staticmethod
    def _spin(value,minimum,maximum,decimals):
        w=QtWidgets.QDoubleSpinBox();w.setRange(minimum,maximum);w.setDecimals(decimals);w.setValue(value);w.setKeyboardTracking(False);return w

    def error(self,e):
        self.status.showMessage(str(e),15000)
        QtWidgets.QMessageBox.critical(self,"MASW Studio",str(e))

    def open_file(self):
        path,_=QtWidgets.QFileDialog.getOpenFileName(self,"Open SEG-2 shot",str(Path.home()),"SEG-2 (*.dat *.sg2 *.seg2);;All files (*.*)")
        if not path:return
        try:
            self.stream,matrix,self.report=read_seg2(path);valid=np.asarray(self.report['valid_channels_1based'],int)-1
            if len(valid)<4:raise ValueError(f"Only {len(valid)} usable channels; at least four are required.")
            rx=np.asarray(self.report['receiver_locations_m'],float)[valid];sx=float(self.report['source_location'])
            if not np.all(np.isfinite(rx)) or not np.all(np.isfinite(np.diff(rx))) or np.any(np.diff(rx)<=0):raise ValueError("Receiver coordinates are missing or not increasing; correct geometry before processing.")
            dx=np.diff(rx)
            if not np.allclose(dx,np.median(dx),rtol=1e-5,atol=1e-5):raise ValueError("Receiver spacing is irregular. MASWavesPy assumes equally spaced channels; resample the geometry before processing.")
            if np.any(np.diff(valid)!=1):raise ValueError("Usable channels are not contiguous; cannot silently close a channel gap.")
            if sx<rx[0]: direction='forward';offset=rx[0]-sx
            elif sx>rx[-1]:direction='reverse';offset=sx-rx[-1]
            else:
                left=np.flatnonzero(rx<sx);right=np.flatnonzero(rx>sx)
                candidates=[(len(right),'forward',right),(len(left),'reverse',left)]; candidates=[x for x in candidates if x[0]>=4]
                if not candidates:raise ValueError("Source is inside the spread and neither direction has four channels.")
                _,direction,keep=max(candidates,key=lambda q:(q[0],q[1]=='forward'));valid=valid[keep];rx=rx[keep];offset=abs(rx[0]-sx) if direction=='forward' else abs(sx-rx[-1])
            self.path=Path(path);self.file_edit.setText(path);self.profile_edit.setText(self.path.stem)
            self.raw=matrix[:,valid].copy();self.traces=self.raw.copy();self.dx.setValue(float(np.median(np.diff(rx))));self.offset.setValue(float(offset));self.fs.setValue(float(self.report['sampling_rate_hz']));self.direction.setCurrentText(direction)
            self.header.setPlainText(f"{self.path.name}\nChannels recorded: {self.report['total_traces']} | active: {len(valid)} | empty excluded: {self.report['empty_or_invalid_channels_1based']}\nSamples: {self.report['samples']} | dt: {self.report['sample_interval_ms']:.6g} ms | duration: {self.report['samples']/self.report['sampling_rate_hz']:.4g} s\nSource x: {sx:g} m | first active receiver x: {rx[0]:g} m | dx: {np.median(np.diff(rx)):g} m\nSEG-2 vendor header note: {'present; informational only' if self.report['vendor_header_warning'] else 'none'}\nHeader fields: {', '.join(self.report['header_keys'])}")
            self.status.showMessage(f"Loaded {self.path.name}; {len(valid)} active traces.",10000);self.build_record()
        except Exception as e:self.error(e)

    def build_record(self):
        if self.traces is None:raise RuntimeError("Open a SEG-2 file first.")
        self.record=wavefield.RecordMC(site=self.site_edit.text() or 'Site',profile=self.profile_edit.text() or (self.path.stem if self.path else 'Profile'),traces=np.asarray(self.traces,float),n=self.traces.shape[1],direction=self.direction.currentText(),dx=self.dx.value(),x1=self.offset.value(),fs=self.fs.value(),f_pick_min=self.pick_min.value(),file_name=str(self.path) if self.path else None)
        self.draw_traces()

    def draw_traces(self):
        if self.traces is None:return
        self.trace_plot.reset();ax=self.trace_plot.ax;data=self.traces.copy();dt=1/self.fs.value();t=np.arange(data.shape[0])*dt
        if self.demean.isChecked():data-=np.mean(data,axis=0,keepdims=True)
        if self.agc.isChecked():
            win=max(5,int(.05*self.fs.value()));kernel=np.ones(win)/win
            env=np.sqrt(np.maximum(1e-20,np.apply_along_axis(lambda x:np.convolve(x*x,kernel,mode='same'),0,data)))
            data=data/env
        if self.invert.isChecked():data=-data
        if self.time_gain.value():data*=np.maximum(t[:,None],dt)**self.time_gain.value()
        data*=self.gain.value();peak=np.nanpercentile(np.abs(data),99.5);scale=max(peak*self.clip.value(),1e-20);data=np.clip(data,-scale,scale)/scale
        offsets=np.arange(data.shape[1])*self.dx.value()
        if self.trace_style.currentIndex()==2:
            ax.imshow(data.T,aspect='auto',origin='upper',extent=[t[0],t[-1],offsets[-1]+self.dx.value()/2,offsets[0]-self.dx.value()/2],cmap='gray',vmin=-1,vmax=1)
            ax.set_xlabel('Time (s)');ax.set_ylabel('Receiver offset along spread (m)')
        else:
            for i,x in enumerate(offsets):
                curve=data[:,i]*self.dx.value()*.45+x;ax.plot(curve,t,color='#73d1c7',lw=.75)
                if self.trace_style.currentIndex()==1:ax.fill_betweenx(t,x,curve,where=curve>=x,color='#73d1c7',alpha=.55,lw=0)
            ax.set_ylim(t[-1],t[0]);ax.set_xlabel('Receiver offset + normalized amplitude (m)');ax.set_ylabel('Time (s)')
        ax.set_title(f"{self.path.name if self.path else 'Shot gather'} · display gain only");ax.grid(alpha=.2);self.trace_plot.draw_idle()

    def apply_filters(self):
        try:
            if self.raw is None:raise RuntimeError("Open a SEG-2 file first.")
            hp,lp=self.highpass.value(),self.lowpass.value();nyq=self.fs.value()/2
            if (hp and hp>=nyq) or (lp and lp>=nyq) or (hp and lp and hp>=lp):raise ValueError("Require cutoffs below Nyquist; when both are active, high-pass must be below low-pass.")
            data=self.raw.copy();sos=None
            if hp and lp:sos=butter(4,[hp,lp],btype='bandpass',fs=self.fs.value(),output='sos')
            elif hp:sos=butter(4,hp,btype='highpass',fs=self.fs.value(),output='sos')
            elif lp:sos=butter(4,lp,btype='lowpass',fs=self.fs.value(),output='sos')
            if sos is not None:data=sosfiltfilt(sos,data,axis=0)
            self.traces=data;self.element=None;self.clear_picks();self.build_record();self.status.showMessage("Processing filter applied; prior picks cleared. Display gain controls remain display-only.",10000)
        except Exception as e:self.error(e)

    def reset_processing(self):
        if self.raw is None:return
        self.traces=self.raw.copy();self.element=None;self.clear_picks();self.build_record();self.status.showMessage("Raw traces restored; picks cleared.",8000)

    def compute_dispersion(self):
        try:
            if self.record is None:self.build_record()
            if self.fmax.value()<=self.fmin.value():raise ValueError("f max must exceed f min.")
            self.element=compute_element_dc(self.record,self.cmin.value(),self.cmax.value(),self.cstep.value(),method=self.method.currentData(),time_start_ms=self.tstart.value(),time_end_ms=self.tend.value(),taper_percent=self.taper.value())
            f=np.asarray(self.element.f,float);c=np.asarray(self.element.c,float);A=np.asarray(self.element.A,float)
            mask=(f>0)&(f>=self.fmin.value())&(f<=self.fmax.value())
            if not np.any(mask):raise ValueError("No positive frequency bins lie in the selected range.")
            self.disp_plot.reset();ax=self.disp_plot.ax
            image=A[mask,:].T
            mesh=ax.pcolormesh(f[mask],c,image,shading='auto',cmap='turbo',vmin=0,vmax=max(float(np.nanpercentile(image,99.5)),1e-12))
            ax.set_xlabel('Frequency (Hz)');ax.set_ylabel('Rayleigh phase velocity (m/s)');ax.set_title(f"{self.path.name if self.path else ''} · {self.method.currentText()}");self.disp_plot.figure.colorbar(mesh,ax=ax,label='Normalized phase coherence')
            if len(self.frequencies):ax.plot(self.frequencies,self.velocities,'wo-',lw=1.5,ms=4,label='Current picks');ax.legend()
            self.disp_plot.draw_idle();self.status.showMessage(f"Computed spectrum: {mask.sum()} positive-frequency bins × {len(c)} velocities.",10000)
        except Exception as e:self.error(e)

    def set_pick_mode(self,on):
        self.pick_mode=on;self.pick_btn.setText("انقر داخل الصورة لإضافة نقاط" if on else "ابدأ الالتقاط بالنقر")

    def on_dispersion_click(self,event):
        if not self.pick_mode or event.inaxes is not self.disp_plot.ax or event.xdata is None:return
        if self.element is None:return
        f=float(event.xdata);c=float(event.ydata);fgrid=np.asarray(self.element.f);pos=np.flatnonzero((fgrid>0)&(fgrid>=self.fmin.value())&(fgrid<=self.fmax.value()))
        if len(pos):f=float(fgrid[pos[np.argmin(np.abs(fgrid[pos]-f))]])
        cgrid=np.asarray(self.element.c);c=float(cgrid[np.argmin(np.abs(cgrid-c))])
        if len(self.frequencies) and np.min(np.abs(self.frequencies-f))<1e-7:
            idx=int(np.argmin(np.abs(self.frequencies-f)));self.velocities[idx]=c;self.lower[idx]=c*.95;self.upper[idx]=c*1.05
        else:
            self.frequencies=np.r_[self.frequencies,f];self.velocities=np.r_[self.velocities,c];self.lower=np.r_[self.lower,c*.95];self.upper=np.r_[self.upper,c*1.05]
        self._sort_curve();self.populate_curve_table();self.draw_pick_overlay()

    def draw_pick_overlay(self):
        if self.element is None:return
        for line in list(self.disp_plot.ax.lines):line.remove()
        if len(self.frequencies):self.disp_plot.ax.plot(self.frequencies,self.velocities,'wo-',lw=1.5,ms=4,label='Current picks')
        self.disp_plot.draw_idle()

    def _sort_curve(self):
        if len(self.frequencies):
            order=np.argsort(self.frequencies);self.frequencies=self.frequencies[order];self.velocities=self.velocities[order];self.lower=self.lower[order];self.upper=self.upper[order]

    def populate_curve_table(self):
        self.curve_table.setRowCount(len(self.frequencies))
        for r,vals in enumerate(zip(self.frequencies,self.velocities,self.lower,self.upper)):
            for col,val in enumerate(vals):self.curve_table.setItem(r,col,QtWidgets.QTableWidgetItem(f"{val:.6g}"))
        self.plot_curve()

    def read_table(self):
        values=[]
        for r in range(self.curve_table.rowCount()):
            row=[]
            for c in range(4):
                item=self.curve_table.item(r,c)
                if item is None:raise ValueError(f"Curve row {r+1} is incomplete.")
                row.append(float(item.text()))
            values.append(row)
        a=np.asarray(values,float)
        if len(a)<2 or not np.all(np.isfinite(a)):raise ValueError("A curve needs at least two finite points.")
        if np.any(a[:,0]<=0)|np.any(a[:,1:3]<=0):raise ValueError("Frequency and velocities must be positive.")
        if np.any(a[:,3]<a[:,1]) or np.any(a[:,1]<a[:,2]):raise ValueError("Require lower ≤ velocity ≤ upper for every point.")
        order=np.argsort(a[:,0]);a=a[order]
        if np.any(np.diff(a[:,0])<=0):raise ValueError("The RST export needs unique frequencies; resolve duplicate picks first.")
        return a

    def plot_curve(self):
        self.curve_plot.reset();ax=self.curve_plot.ax
        if len(self.frequencies):
            try:a=self.read_table();f,c,lo,up=a.T
            except Exception:f,c,lo,up=self.frequencies,self.velocities,self.lower,self.upper
            ax.fill_between(f,lo,up,color='#e9a14b',alpha=.2,label='Editable bounds');ax.plot(f,c,'o-',color='#4ed6c4',label='Phase velocity')
            ax.set_xlabel('Frequency (Hz)');ax.set_ylabel('Rayleigh phase velocity (m/s)');ax.legend()
        ax.grid(alpha=.3);self.curve_plot.draw_idle()

    def clear_picks(self):
        self.frequencies=np.array([]);self.velocities=np.array([]);self.lower=np.array([]);self.upper=np.array([]);self.populate_curve_table()

    def add_curve_row(self):
        r=self.curve_table.rowCount();self.curve_table.insertRow(r)
        for col,val in enumerate(["10","300","285","315"]):self.curve_table.setItem(r,col,QtWidgets.QTableWidgetItem(val))
        self.plot_curve()

    def remove_curve_row(self):
        rows=sorted({i.row() for i in self.curve_table.selectedIndexes()},reverse=True)
        if not rows:return
        for r in rows:self.curve_table.removeRow(r)
        self.plot_curve()

    def cut_curve(self):
        try:
            a=self.read_table();keep=(a[:,0]>=self.cut_min.value())&(a[:,0]<=self.cut_max.value());a=a[keep]
            if len(a)<2:raise ValueError("Cut would leave fewer than two points.")
            self.frequencies,self.velocities,self.lower,self.upper=a.T;self.populate_curve_table();self.status.showMessage(f"Kept {len(a)} picks in the selected frequency range.",8000)
        except Exception as e:self.error(e)

    def import_curve(self):
        path,_=QtWidgets.QFileDialog.getOpenFileName(self,"Open picked curve",str(Path.home()),"Curve files (*.rst *.csv);;All files (*.*)")
        if not path:return
        try:
            if path.lower().endswith('.rst'):
                data=read_rst(path);f,c=data['frequency'],data['velocity']
            else:
                import pandas as pd
                df=pd.read_csv(path);cols={x.lower():x for x in df.columns}
                fk=next((v for k,v in cols.items() if 'frequency' in k or k in ('f','freq')),None)
                ck=next((v for k,v in cols.items() if 'velocity' in k or k in ('c','phase_velocity')),None)
                if fk is None or ck is None:raise ValueError("CSV needs frequency and phase_velocity columns.")
                f=df[fk].to_numpy(float);c=df[ck].to_numpy(float)
            self.frequencies=f;self.velocities=c;self.lower=c*.95;self.upper=c*1.05;self._sort_curve();self.populate_curve_table();self.tabs.setCurrentIndex(3);self.status.showMessage(f"Loaded {len(f)} curve points from {Path(path).name}.",8000)
        except Exception as e:self.error(e)

    def export_csv(self):
        try:
            a=self.read_table();path,_=QtWidgets.QFileDialog.getSaveFileName(self,"Save dispersion CSV",str((self.path.parent if self.path else Path.home())/f"{self.profile_edit.text()}_dispersion.csv"),"CSV (*.csv)")
            if not path:return
            import pandas as pd
            pd.DataFrame({'frequency_Hz':a[:,0],'phase_velocity_m_s':a[:,1],'lower_m_s':a[:,2],'upper_m_s':a[:,3],'wavelength_m':a[:,1]/a[:,0]}).to_csv(path,index=False)
            self.status.showMessage(f"Saved CSV: {path}",8000)
        except Exception as e:self.error(e)

    def export_rst(self):
        try:
            a=self.read_table();path,_=QtWidgets.QFileDialog.getSaveFileName(self,"Export WaveEq RST",str((self.path.parent if self.path else Path.home())/f"{self.profile_edit.text()}_dispersion.rst"),"WaveEq RST (*.rst)")
            if not path:return
            if not path.lower().endswith('.rst'):path+='.rst'
            write_rst(path,a[:,0],a[:,1]);self.status.showMessage(f"Exported {len(a)} picks to WaveEq RST: {path}",10000)
        except Exception as e:self.error(e)

    def generate_initial_model(self):
        try:
            a=self.read_table();n=self.layer_count.value();depth=self.model_depth.value();factor=self.vs_factor.value()
            if depth<=0 or factor<=0:raise ValueError("Depth and Vs factor must be positive.")
            h=np.full(n,depth/n);z=np.cumsum(h)-h/2;z_app=(a[:,1]/a[:,0])/3;vs_app=a[:,1]*factor
            uz,inv=np.unique(z_app,return_inverse=True);uv=np.array([vs_app[inv==j].mean() for j in range(len(uz))])
            beta=np.r_[np.interp(z,uz,uv,left=uv[0],right=uv[-1]),uv[-1]]
            nu=self.poisson.value();vp_factor=np.sqrt(2*(1-nu)/(1-2*nu));alpha=beta*vp_factor;rho=np.full(n+1,self.rho0.value())
            self.n_unsat.setMaximum(n+1);self.n_unsat.setValue(min(self.n_unsat.value(),n+1));self.reversals.setMaximum(n)
            self._fill_model_table(h,beta,alpha,rho);self.final_profile=None
            depth_covered=float(np.max(z_app));self.inv_note.setText(f"Initial model: {n} layers + half-space. Maximum apparent λ/3 depth = {depth_covered:.2f} m. Values deeper than this are extrapolated; Vp and density are assumptions. Review/edit table before forward/inversion.")
            self.plot_model(beta,np.r_[np.cumsum(h),max(depth, np.sum(h)*1.15)],"Initial Vs-depth model")
        except Exception as e:self.error(e)

    def _fill_model_table(self,h,beta,alpha,rho):
        self.model_table.setRowCount(len(beta))
        for i in range(len(beta)):
            vals=["Half-space" if i==len(h) else f"Layer {i+1}","∞" if i==len(h) else f"{h[i]:.6g}",f"{beta[i]:.6g}",f"{alpha[i]:.6g}",f"{rho[i]:.6g}"]
            for j,val in enumerate(vals):
                item=QtWidgets.QTableWidgetItem(val)
                if j==0 or (i==len(h) and j==1):item.setFlags(item.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
                self.model_table.setItem(i,j,item)

    def _model_values(self):
        n=self.model_table.rowCount()-1
        if n<1:raise ValueError("Build the initial model first.")
        try:
            h=np.array([float(self.model_table.item(i,1).text()) for i in range(n)])
            beta=np.array([float(self.model_table.item(i,2).text()) for i in range(n+1)])
            alpha=np.array([float(self.model_table.item(i,3).text()) for i in range(n+1)])
            rho=np.array([float(self.model_table.item(i,4).text()) for i in range(n+1)])
        except Exception as e:raise ValueError("Check every editable model cell; it must contain a number.") from e
        if np.any(h<=0) or np.any(beta<=0) or np.any(alpha<=0) or np.any(rho<=0):raise ValueError("All finite thicknesses, velocities and densities must be positive.")
        if np.any(alpha<=np.sqrt(4/3)*beta):raise ValueError("Each Vp must exceed sqrt(4/3) × Vs for a valid elastic model.")
        return h,beta,alpha,rho

    def forward_initial(self):
        try:
            a=self.read_table();h,beta,alpha,rho=self._model_values();wave=beta[0]*0+a[:,1]/a[:,0]
            pred=forward_fdma(wave,alpha,beta,rho,h,step=self.inv_step.value(),c_min=self.inv_cmin.value(),c_max=self.inv_cmax.value())
            self.inv_plot.reset();ax=self.inv_plot.ax;ax.fill_between(a[:,0],a[:,2],a[:,3],alpha=.2,label='Pick bounds');ax.plot(a[:,0],a[:,1],'ko',label='Observed');ax.plot(a[:,0],pred,'r.-',label='Initial model FDMA');ax.set_xlabel('Frequency (Hz)');ax.set_ylabel('Phase velocity (m/s)');ax.grid(alpha=.3);ax.legend();self.inv_plot.draw_idle()
            rms=float(np.sqrt(np.mean((pred-a[:,1])**2)));self.inv_note.setText(f"Initial model forward check: RMSE {rms:.2f} m/s. This is a response check, not inversion validation.")
        except Exception as e:self.error(e)

    def run_inversion(self):
        try:
            a=self.read_table();h,beta,alpha,rho=self._model_values();n=len(h)
            n_unsat=self.n_unsat.value()
            if n_unsat<0 or n_unsat>n+1:raise ValueError("Unsaturated layer count must be 0–n+1.")
            if self.inv_cmax.value()<=self.inv_cmin.value():raise ValueError("Trial c max must exceed trial c min.")
            initial={'n':n,'n_unsat':n_unsat,'alpha':alpha,'nu_unsat':self.poisson.value(),'alpha_sat':self.alpha_sat.value(),'beta':beta,'rho':rho,'h':h,'reversals':min(self.reversals.value(),n)}
            ctest={'min':self.inv_cmin.value(),'max':self.inv_cmax.value(),'step':self.inv_step.value(),'delta_c':self.inv_delta.value()}
            settings={'run':self.mc_runs.value(),'bs':self.mc_bs.value(),'bh':self.mc_bh.value(),'N_max':self.mc_nmax.value()}
            curve=(a[:,0].copy(),a[:,1].copy(),a[:,2].copy(),a[:,3].copy())
            self.run_inv_btn.setEnabled(False);self.inv_note.setText("Monte Carlo عكس يعمل في الخلفية؛ يمكنك متابعة استعمال الواجهة.")
            self.worker=InversionWorker(curve,initial,ctest,settings,self.site_edit.text(),self.profile_edit.text());self.worker.finished_model.connect(self.inversion_finished);self.worker.failed.connect(self.inversion_failed);self.worker.start()
        except Exception as e:self.error(e)

    def inversion_failed(self,message):
        self.run_inv_btn.setEnabled(True);self.inv_note.setText("فشل العكس: "+message);QtWidgets.QMessageBox.critical(self,"1D inversion",message)

    def inversion_finished(self,inv,result,count):
        self.run_inv_btn.setEnabled(True);self.inversion=inv
        if not count:
            self.final_profile=None;self.inv_note.setText("اكتمل البحث لكن لم يقع أي نموذج sampled داخل حدود المنحنى. وسّع حدود السرعة/الالتقاط أو زد عينات MC؛ لا أعرض نموذجًا نهائيًا مضللًا.");return
        beta=np.asarray(result['beta'],float);z=np.asarray(result['z'],float);h=np.diff(np.r_[0,z]);alpha=np.median(np.asarray(inv.selected['alpha'],float),axis=0);rho=np.median(np.asarray(inv.selected['rho'],float),axis=0)
        self.final_profile={'beta':beta,'z':z,'h':h,'alpha':alpha,'rho':rho,'count':count}
        self._fill_model_table(h,beta,alpha,rho);self.plot_model(beta,np.r_[z,max(z[-1]*1.15,z[-1]+1)],"Selected-model median Vs profile")
        self.inv_note.setText(f"MC complete: {count} models lie inside the picked bounds. Displayed median Vs profile; bounds are percentile ranges across accepted models. Inspect response and geological plausibility before using it.")

    def plot_model(self,beta,depths,title):
        self.inv_plot.reset();ax=self.inv_plot.ax;beta=np.asarray(beta);z=np.asarray(depths)
        xx=[];yy=[]
        for i,v in enumerate(beta):
            top=0 if i==0 else z[i-1];bottom=z[i] if i<len(z) else z[-1]*1.15
            xx.extend([v,v]);yy.extend([top,bottom])
        ax.plot(xx,yy,'o-',color='#4ed6c4');ax.set_ylim(yy[-1],0);ax.set_xlabel('Vs (m/s)');ax.set_ylabel('Depth (m)');ax.set_title(title);ax.grid(alpha=.3);self.inv_plot.draw_idle()

    def export_model(self):
        try:
            h,beta,alpha,rho=self._model_values();path,_=QtWidgets.QFileDialog.getSaveFileName(self,"Save Vs model CSV",str((self.path.parent if self.path else Path.home())/f"{self.profile_edit.text()}_Vs_model.csv"),"CSV (*.csv)")
            if not path:return
            import pandas as pd
            depth=np.r_[np.cumsum(h),np.nan];pd.DataFrame({'layer':[f'Layer {i+1}' for i in range(len(beta)-1)]+['Half-space'],'bottom_depth_m':depth,'thickness_m':np.r_[h,np.nan],'Vs_m_s':beta,'Vp_m_s':alpha,'density_kg_m3':rho}).to_csv(path,index=False)
            self.status.showMessage(f"Saved model CSV: {path}",8000)
        except Exception as e:self.error(e)

    def load_many_rst(self):
        paths,_=QtWidgets.QFileDialog.getOpenFileNames(self,"Add WaveEq dispersion curves",str(Path.home()),"WaveEq RST (*.rst)")
        for name in paths:
            try:
                path=Path(name);key=str(path.resolve())
                if key in self.rst_curves:continue
                curve=read_rst(path);self.rst_curves[key]={'name':path.name,'frequency':curve['frequency'],'velocity':curve['velocity']}
                r=self.rst_table.rowCount();self.rst_table.insertRow(r)
                item=QtWidgets.QTableWidgetItem(path.name);item.setData(QtCore.Qt.ItemDataRole.UserRole,key);item.setToolTip(key)
                self.rst_table.setItem(r,0,item);self.rst_table.setItem(r,1,QtWidgets.QTableWidgetItem(""));self.rst_table.setItem(r,2,QtWidgets.QTableWidgetItem(str(len(curve['frequency']))))
            except Exception as e:QtWidgets.QMessageBox.warning(self,"RST import",f"{Path(name).name}: {e}")
        self.status.showMessage(f"Loaded {self.rst_table.rowCount()} RST curve(s). Assign station x coordinates before combining.",8000)

    def selected_rst_rows(self,require_x=True):
        rows=sorted({ix.row() for ix in self.rst_table.selectedIndexes()})
        if not rows:raise ValueError("Select one or more curve rows first.")
        out=[]
        for row in rows:
            key=self.rst_table.item(row,0).data(QtCore.Qt.ItemDataRole.UserRole);raw_x=self.rst_table.item(row,1).text().strip()
            if require_x and not raw_x:raise ValueError(f"Enter the surveyed station x coordinate for {self.rst_table.item(row,0).text()} before averaging.")
            x=float(raw_x) if raw_x else None
            out.append((key,x,self.rst_curves[key]))
        return out

    def use_single_rst(self):
        try:
            selected=self.selected_rst_rows(require_x=False)
            if len(selected)!=1:raise ValueError("Select exactly one RST row for an independent 1D inversion.")
            _,_,curve=selected[0];c=np.asarray(curve['velocity']);self.frequencies=np.asarray(curve['frequency']);self.velocities=c.copy();self.lower=c*.95;self.upper=c*1.05;self.populate_curve_table();self.tabs.setCurrentIndex(3)
            self.status.showMessage("Selected RST loaded as one independent 1D dispersion curve; ±5% bounds are provisional and editable.",10000)
        except Exception as e:self.error(e)

    def combine_rst_selection(self):
        try:
            selected=self.selected_rst_rows(require_x=self.avg_mode.currentIndex()==0);self.combine_plot.reset();ax=self.combine_plot.ax
            for _,_,curve in selected:ax.plot(curve['frequency'],curve['velocity'],'o-',ms=3,label=curve['name'])
            ax.set_xlabel('Frequency (Hz)');ax.set_ylabel('Phase velocity (m/s)');ax.grid(alpha=.25);ax.legend();self.combine_plot.draw_idle()
            if self.avg_mode.currentIndex()==1:
                self.status.showMessage("Curves shown separately. No averaged curve was created for inversion.",10000);return
            xs=np.asarray([v[1] for v in selected]);
            if np.ptp(xs)>1e-3:raise ValueError("The selected files have different station x coordinates. Average only curves from the same station; select one x group.")
            tol=self.freq_tol.value();rows=[]
            for key,_,curve in selected:
                f=np.asarray(curve['frequency'],float);c=np.asarray(curve['velocity'],float)
                if len(f)>1 and np.any(np.diff(f)<=tol):raise ValueError(f"{curve['name']} has duplicate/near-duplicate frequencies; isolate one dispersion mode before averaging.")
                rows.extend((float(fi),float(ci),curve['name']) for fi,ci in zip(f,c))
            rows.sort();groups=[]
            for row in rows:
                if not groups or row[0]-groups[-1][0][0]>tol:groups.append([row])
                else:groups[-1].append(row)
            if len(groups)<3:raise ValueError("Average produced fewer than three distinct frequencies.")
            f=[];c=[];lo=[];up=[];ns=self.n_sigma.value()
            for group in groups:
                gv=np.asarray([r[1] for r in group]);mean=float(gv.mean());freq=float(np.mean([r[0] for r in group]))
                spread=float(np.std(gv,ddof=1)) if len(gv)>1 else 0.
                if spread>0 and ns>0:lower=max(1e-6,mean-ns*spread);upper=mean+ns*spread
                else:lower=.95*mean;upper=1.05*mean
                f.append(freq);c.append(mean);lo.append(lower);up.append(upper)
            self.frequencies=np.asarray(f);self.velocities=np.asarray(c);self.lower=np.asarray(lo);self.upper=np.asarray(up);self.populate_curve_table();self.tabs.setCurrentIndex(3)
            self.status.showMessage(f"Combined {len(selected)} same-station RST curves: {len(f)} frequency groups; between-curve spread supplies bounds where present. Review before inversion.",12000)
        except Exception as e:self.error(e)

    def add_section_model(self):
        try:
            if not self.final_profile:raise ValueError("Run 1D inversion and obtain accepted models first.")
            model={'name':self.profile_edit.text() or f"Profile {len(self.section_profiles)+1}",'x_m':self.section_x.value(),'z_m':np.asarray(self.final_profile['z'],float).copy(),'vs_m_s':np.asarray(self.final_profile['beta'],float).copy()}
            self.section_profiles.append(model);self.refresh_section_table();self.status.showMessage(f"Added {model['name']} at x={model['x_m']:g} m.",8000)
        except Exception as e:self.error(e)

    def import_section_model(self):
        path,_=QtWidgets.QFileDialog.getOpenFileName(self,"Import 1D model CSV",str(Path.home()),"CSV (*.csv)")
        if not path:return
        try:
            import pandas as pd
            df=pd.read_csv(path);cols={x.lower():x for x in df.columns}
            vk=next((v for k,v in cols.items() if k in ('vs_m_s','vs','vs (m/s)')),None)
            zk=next((v for k,v in cols.items() if 'bottom_depth' in k or k in ('z_m','depth_m')),None)
            if vk is None or zk is None:raise ValueError("Model CSV needs Vs_m_s and bottom_depth_m (or depth_m) columns.")
            vs_all=df[vk].to_numpy(float);z_all=df[zk].to_numpy(float);z=z_all[np.isfinite(z_all)];vs=vs_all[np.isfinite(vs_all)]
            if len(vs)!=len(z)+1:
                # Exported MASW Studio tables keep a NaN depth for the half-space.
                raise ValueError("Expected N finite interface depths and N+1 layer Vs values, with NaN depth for half-space.")
            model={'name':Path(path).stem,'x_m':self.section_x.value(),'y_m':self.section_y.value(),'z_m':z,'vs_m_s':vs};self.section_profiles.append(model);self.refresh_section_table()
            self.status.showMessage(f"Imported model at x={model['x_m']:g}, y={model['y_m']:g} m; adjust coordinates to survey positions.",10000)
        except Exception as e:self.error(e)

    def refresh_section_table(self):
        self.section_table.setRowCount(len(self.section_profiles))
        for r,m in enumerate(self.section_profiles):
            self.section_table.setItem(r,0,QtWidgets.QTableWidgetItem(m['name']));self.section_table.setItem(r,1,QtWidgets.QTableWidgetItem(f"{m['x_m']:.6g}"));self.section_table.setItem(r,2,QtWidgets.QTableWidgetItem(f"{m.get('y_m',0.0):.6g}"));self.section_table.setItem(r,3,QtWidgets.QTableWidgetItem(str(len(m['z_m']))));self.section_table.setItem(r,4,QtWidgets.QTableWidgetItem(f"{m['z_m'][-1]:.6g}"))
        ys=sorted(set(round(float(m.get('y_m',0.0)),6) for m in self.section_profiles));current=self.line_y.currentData();self.line_y.blockSignals(True);self.line_y.clear()
        for y in ys:self.line_y.addItem(f"2D line at y={y:g} m",y)
        if current is not None:
            idx=self.line_y.findData(current)
            if idx>=0:self.line_y.setCurrentIndex(idx)
        self.line_y.blockSignals(False)

    def remove_section_models(self):
        rows=sorted({ix.row() for ix in self.section_table.selectedIndexes()},reverse=True)
        for r in rows:self.section_profiles.pop(r)
        self.refresh_section_table()

    def make_section(self):
        try:
            if self.section_table.rowCount()!=len(self.section_profiles):raise RuntimeError("Section profile list is inconsistent.")
            for r,m in enumerate(self.section_profiles):m['x_m']=float(self.section_table.item(r,1).text());m['y_m']=float(self.section_table.item(r,2).text())
            line_y=self.line_y.currentData()
            if line_y is None:raise ValueError("Add at least two 1D profiles on one surveyed y line.")
            line=[m for m in self.section_profiles if np.isclose(m.get('y_m',0.0),float(line_y),rtol=0,atol=1e-6)]
            section=build_vs_section(line,x_step_m=self.section_dx.value(),z_step_m=self.section_dz.value(),z_max_m=self.section_zmax.value())
            self.section=section;self.section_plot.reset();ax=self.section_plot.ax
            mesh=ax.pcolormesh(section['x_m'],section['z_m'],section['vs_m_s'],shading='nearest',cmap='turbo');ax.set_xlabel('Profile position x (m)');ax.set_ylabel('Depth (m)');ax.set_title('Interpolated MASW Vs section — independent 1D models');ax.invert_yaxis();self.section_plot.figure.colorbar(mesh,ax=ax,label='Vs (m/s)');self.section_plot.draw_idle()
            self.status.showMessage(f"Built interpolated section {section['vs_m_s'].shape[1]} × {section['vs_m_s'].shape[0]} cells; no lateral extrapolation outside stations.",10000)
        except Exception as e:self.error(e)

    def export_section(self):
        try:
            if not getattr(self,'section',None):raise RuntimeError("Build the 2D section first.")
            path,_=QtWidgets.QFileDialog.getSaveFileName(self,"Export 2D section grid",str(Path.home()/"MASW_Vs_section.csv"),"CSV (*.csv)")
            if not path:return
            import pandas as pd
            s=self.section;X,Z=np.meshgrid(s['x_m'],s['z_m']);pd.DataFrame({'x_m':X.ravel(),'depth_m':Z.ravel(),'Vs_m_s':s['vs_m_s'].ravel()}).to_csv(path,index=False)
            self.status.showMessage(f"Exported interpolated 2D grid: {path}",8000)
        except Exception as e:self.error(e)

    def make_volume(self):
        try:
            if self.section_table.rowCount()!=len(self.section_profiles):raise RuntimeError("Section profile list is inconsistent.")
            for r,m in enumerate(self.section_profiles):m['x_m']=float(self.section_table.item(r,1).text());m['y_m']=float(self.section_table.item(r,2).text())
            volume=build_vs_volume(self.section_profiles,x_step_m=self.vol_dx.value(),y_step_m=self.vol_dy.value(),z_step_m=self.vol_dz.value(),z_max_m=self.vol_zmax.value())
            self.volume=volume;self.vol_depth.setRange(float(volume['z_m'][0]),float(volume['z_m'][-1]));self.vol_depth.setValue(float(volume['z_m'][len(volume['z_m'])//2]))
            self.draw_volume_slice();finite=np.isfinite(volume['vs_m_s']);self.volume_note.setText(f"Interpolated volume: shape z,y,x={volume['vs_m_s'].shape}; finite cells {int(finite.sum())}/{finite.size}. Outside the station convex hull remains blank; this is spatial interpolation, not joint 3D inversion.")
        except Exception as e:self.error(e)

    def draw_volume_slice(self,*_):
        volume=getattr(self,'volume',None)
        if volume is None:return
        k=int(np.argmin(np.abs(volume['z_m']-self.vol_depth.value())));self.volume_plot.reset();ax=self.volume_plot.ax
        X,Y=np.meshgrid(volume['x_m'],volume['y_m'],indexing='xy');values=np.ma.masked_invalid(volume['vs_m_s'][k])
        mesh=ax.pcolormesh(X,Y,values,shading='nearest',cmap='turbo');ax.set_xlabel('X (m)');ax.set_ylabel('Y (m)');ax.set_title(f"Horizontal Vs slice at z={volume['z_m'][k]:g} m");ax.set_aspect('equal',adjustable='box');self.volume_plot.figure.colorbar(mesh,ax=ax,label='Vs (m/s)');self.volume_plot.draw_idle()

    def export_volume(self):
        try:
            volume=getattr(self,'volume',None)
            if volume is None:raise RuntimeError("Build the 3D volume first.")
            path,_=QtWidgets.QFileDialog.getSaveFileName(self,"Export 3D interpolated grid",str(Path.home()/"MASW_Vs_volume.csv"),"CSV (*.csv)")
            if not path:return
            import pandas as pd
            X,Y,Z=np.meshgrid(volume['x_m'],volume['y_m'],volume['z_m'],indexing='xy')
            pd.DataFrame({'x_m':X.ravel(),'y_m':Y.ravel(),'depth_m':Z.ravel(),'Vs_m_s':volume['vs_m_s'].transpose(1,2,0).ravel()}).to_csv(path,index=False)
            self.status.showMessage(f"Exported 3D interpolated volume: {path}",9000)
        except Exception as e:self.error(e)


def main():
    app=QtWidgets.QApplication(sys.argv);app.setApplicationName("MASW Studio")
    win=MASWStudioDesktop();win.show();sys.exit(app.exec())


if __name__=='__main__':main()
