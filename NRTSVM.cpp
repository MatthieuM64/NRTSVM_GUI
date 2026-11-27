/*C++ CODE - MANGEAT MATTHIEU - 2026*/
/*NON RECIPROCAL TWO-SPECIES VICSEK MODEL*/

//////////////////////
///// LIBRAIRIES /////
//////////////////////

//Public librairies.
#include <cstdlib>
#include <stdlib.h>
#include <cmath>
#include <vector>
#include <map>
#include <string>
#include <string.h>
#include <ctime>
#include <iostream>
#include <fstream>
#include <sstream>
#include <omp.h>
#include <algorithm>
#include <cstdint>
#include <unordered_set>

#include <QApplication>
#include <QWidget>
#include <QPainter>
#include <QImage>
#include <QColor>
#include <QLabel>
#include <QVBoxLayout>
#include <QCoreApplication>
#include <QThread>
#include <QPushButton>
#include <QHBoxLayout>
#include <QSpinBox>
#include <QDoubleSpinBox>
#include <QComboBox>
#include <QLocale>
#include <clocale>
#include <QDir>
#include <QMessageBox>
#include <QFontDatabase>
#include <QShortcut>
#include <QKeySequence>
#include <QMouseEvent>
#include <QTimer>
#include <functional>

using namespace std;

//Personal libraries.
#include "lib/random_OMP.cpp"
#include "lib/special_functions.cpp"

///////////////////////////////
///// OPENMP VECTOR CLASS /////
///////////////////////////////

template <typename T>
class omp_vector : public vector<T>
{
	private:
	
	omp_lock_t lock;
	
	public:
	
	omp_vector();
	void atomic_push_back(const T &p);
	~omp_vector();
};

template <typename T>
omp_vector<T>::omp_vector()
{
	omp_init_lock(&lock);
}

template <typename T>
void omp_vector<T>::atomic_push_back(const T &p)
{
	omp_set_lock(&lock);
	vector<T>::push_back(p);
	omp_unset_lock(&lock);
}

template <typename T>
omp_vector<T>::~omp_vector()
{
	omp_destroy_lock(&lock);
}

//////////////////////////
///// PARTICLE CLASS /////
//////////////////////////

class particle
{
	public:
	
	double x,y; //Position of the particle.
	int species; //Species of the particle.
	double theta, ctheta, stheta; //Orientation of the particle.
	double theta_avg; //Average orientation in the neighborhood.
	
	particle(const int &LX, const int &LY, const int &species0, const int &init); //Initial position and orientation.
	double band_formation(const double &x0, const double &alpha, const double &kappa, const int &LX);
	void updateTheta(const double &eta); //Update the orientation.
	void move(const double &v0, const int &LX, const int &LY); //Motion of the particle.
};

//Creation of bands.
double particle::band_formation(const double &x0, const double &alpha, const double &kappa, const int &LX)
{
	const double r=ran();
	double XX=0.;
	if (r<kappa)
	{
		XX=x0+alpha*r/kappa;
	}
	else
	{
		XX=x0+(1-alpha)*(r-kappa)/(1-kappa)+alpha;
		theta=-M_PI+2*M_PI*ran(); // Gaseous phase -> change the spin to random.
	}
	return (XX-floor(XX))*LX;
}

//Creation of particles.
particle::particle(const int &LX, const int &LY, const int &species0, const int &init)
{
	static const double alpha=0.125, kappa=0.8;
	
	//Species of the particle.
	species=species0;
	
	//Average orientation.
	theta_avg=0.;
	
	if (init==0) //APF state.
	{
		theta=M_PI*species;
		x=band_formation(0.5*species,alpha,kappa,LX);
		y=LY*ran();
	}
	else if (init==1) //PF state.
	{
		theta=0;
		x=band_formation(0.5*species,alpha,kappa,LX);
		y=LY*ran();
	}
	else if (init==2) //Chiral orientation.
	{
		theta=M_PI/2.*species;
		x=LX*ran();
		y=LY*ran();
	}
	else if (init==3) //Disordered configuration.
	{
		theta=-M_PI+2*M_PI*ran();
		x=LX*ran();
		y=LY*ran();
	}
	else
	{
		cerr << "BAD INIT VALUE: " << init << endl;
		abort();
	}
	ctheta=cos(theta);
	stheta=sin(theta);
}

//Update the orientation.
void particle::updateTheta(const double &eta)
{
	theta = theta_avg + 2*M_PI*eta*(ran()-0.5);
	
	while (theta <= -M_PI) theta += 2*M_PI;
	while (theta > M_PI) theta -= 2*M_PI;
	
	ctheta=cos(theta);
	stheta=sin(theta);
}

//Update the position and the displacement with the new angle.
void particle::move(const double &v0, const int &LX, const int &LY)
{
	//Update of the position (+periodicity).
	x += v0*ctheta;
	y += v0*stheta;
	
	if (x>=LX) x-=LX;
	else if (x<0) x+=LX;
		
	if (y>=LY) y-=LY;
	else if (y<0) y+=LY;
}

///////////////////////////
///// BASIC FUNCTIONS /////
///////////////////////////

//Distance between two particles in periodic space.
double distance2(const particle &part1, const particle &part2, const int &LX, const int &LY)
{
	const double DX=fabs(part1.x-part2.x);
	const double DY=fabs(part1.y-part2.y);	
	return square(min(DX,LX-DX)) + square(min(DY,LY-DY));
}

//Average angle near each particles at time t.
void THETA_AVG(const int &LX, const int &LY, vector<particle> &PART, const double (&Jcoup)[4])
{
	//Create a matrix with particle locations, box[i][j] regroups the particle indices with i<x<i+1 and j<y<j+1.
	static vector< omp_vector<int> > box(LX*LY);
	
	//Resize if the system size changes.
	if (int(box.size())!=LX*LY)
	{
		vector< omp_vector<int> > newbox(LX*LY);
		box.swap(newbox);
	}
	
	//Clear cells while keeping allocated memory.
	#pragma omp parallel for schedule(static)
	for (int k=0; k<LX*LY; k++)
	{
		box[k].clear();
	}

	#pragma omp parallel for default(shared) schedule(static)
	for (int i=0; i<PART.size(); i++)
	{
		box[int(PART[i].x)*LY+int(PART[i].y)].atomic_push_back(i);
	}
	
	#pragma omp parallel for default(shared) schedule(static)
	for (int k=0; k<LX*LY; k++)
	{
		sort(box[k].begin(), box[k].end());
	}
	
	//Calculate the average angle of neighbours.
	#pragma omp parallel for default(shared) schedule(static)
	for (int i=0; i<PART.size(); i++)
	{
		const int X0=int(PART[i].x), Y0=int(PART[i].y);
		
		//Take the average magnetisation for particles in neighbour boxes and with a distance smaller than 1.
		const int xm=X0-1+(X0==0)*LX, xp=X0+1-(X0==LX-1)*LX;
		const int ym=Y0-1+(Y0==0)*LY, yp=Y0+1-(Y0==LY-1)*LY;
		int NN[9]={xm*LY + ym, xm*LY + Y0, xm*LY + yp, X0*LY + ym, X0*LY + Y0, X0*LY + yp, xp*LY + ym, xp*LY + Y0, xp*LY + yp};
		
		double MX=0., MY=0.;		
		for (int k:NN)
		{
			const omp_vector<int> &neighbours=box[k];
			for (int j:neighbours)
			{
				if (distance2(PART[i],PART[j],LX,LY)<1)
				{
					double J=Jcoup[2*PART[i].species+PART[j].species];
					MX+=J*PART[j].ctheta;
					MY+=J*PART[j].stheta;
				}
			}
		}
		PART[i].theta_avg=atan2(MY,MX);
	}
}

// Update particle orientations and positions.
void updateParticles(const int &LX, const int &LY, vector<particle> &PART, const double &v0, const double &eta, const double (&Jcoup)[4])
{
	//Average angle.
	THETA_AVG(LX,LY,PART,Jcoup);

	//Update orientations and positions.
	#pragma omp parallel for default(shared) schedule(static)
	for (int i=0; i<PART.size(); i++)
	{
		PART[i].updateTheta(eta);
		PART[i].move(v0,LX,LY);
	}
}

//Read parameters from command line.
void ReadCommandLine(int argc, char** argv, double &v0, double &eta, double &rho0, double &JAB, double &JBA, int &LX, int &LY, int &tmax, int &init, int &mode, int &RAN, int &THREAD_NUM)
{
 	for( int i = 1; i<argc; i++ )
	{
		
		if (strstr(argv[i], "-v0=" ))
		{
			v0=atof(argv[i]+4);
		}
		else if (strstr(argv[i], "-eta=" ))
		{
			eta=atof(argv[i]+5);
		}
		else if (strstr(argv[i], "-rho0=" ))
		{
			rho0=atof(argv[i]+6);
		}
		else if (strstr(argv[i], "-JAB=" ))
		{
			JAB=atof(argv[i]+5);
		}
		else if (strstr(argv[i], "-JBA=" ))
		{
			JBA=atof(argv[i]+5);
		}
		else if (strstr(argv[i], "-LX=" ))
		{
			LX=atoi(argv[i]+4);
		}
		else if (strstr(argv[i], "-LY=" ))
		{
			LY=atoi(argv[i]+4);
		}
		else if (strstr(argv[i], "-tmax=" ))
		{
			tmax=atoi(argv[i]+6);
		}
		else if (strstr(argv[i], "-init=" ))
		{
			init=atoi(argv[i]+6);
		}
		else if (strstr(argv[i], "-mode=" ))
		{
			mode=atoi(argv[i]+6);
		}
		else if (strstr(argv[i], "-ran=" ))
		{
			RAN=atoi(argv[i]+5);
		}
		else if (strstr(argv[i], "-threads=" ))
		{
			THREAD_NUM=atoi(argv[i]+9);
		}
		else
		{
			cerr << "BAD ARGUMENT : " << argv[i] << endl;
			abort();
		}
	}
}

////////////////
///// GUI /////
///////////////

class SimulationLabel : public QLabel
{
	public:

	SimulationLabel(const int &size_x, const int &size_y) : QLabel(), initialSize(size_x,size_y)
	{
		clickTimer.setSingleShot(true);
		QObject::connect(&clickTimer,&QTimer::timeout,this,[this]()
		{
			if (onClick)
				onClick();
		});
	}

	QSize sizeHint() const override
	{
		return initialSize;
	}

	std::function<void()> onClick;
	std::function<void()> onDoubleClick;

	protected:

	void mousePressEvent(QMouseEvent *event) override
	{
		if (event->button()==Qt::LeftButton)
			clickTimer.start(QApplication::doubleClickInterval());
		else
			QLabel::mousePressEvent(event);
	}

	void mouseDoubleClickEvent(QMouseEvent *event) override
	{
		if (event->button()==Qt::LeftButton)
		{
			clickTimer.stop();
			if (onDoubleClick)
				onDoubleClick();
		}
		else
			QLabel::mouseDoubleClickEvent(event);
	}

	private:

	QSize initialSize;
	QTimer clickTimer;
};

class PowerOfTwoSpinBox : public QSpinBox
{
	public:
	using QSpinBox::QSpinBox;

	void stepBy(int steps) override
	{
	int value = this->value();

	while (steps > 0) {
	    value = std::min(value * 2, maximum());
	    --steps;
	}

	while (steps < 0) {
	    value = std::max(value / 2, minimum());
	    ++steps;
	}

	setValue(value);
	}
};

class TrimmedDoubleSpinBox : public QDoubleSpinBox
{
	public:

	TrimmedDoubleSpinBox()
	{
		setMinimumWidth(60);
	}

	void setAdaptiveStep(bool enabled)
	{
		adaptiveStep=enabled;
	}

	protected:

	QString textFromValue(double value) const override
	{
		QString text=locale().toString(value,'f',decimals());
		if (text.contains(locale().decimalPoint()))
		{
			while (text.endsWith('0'))
				text.chop(1);
			if (text.endsWith(locale().decimalPoint()))
				text.chop(1);
		}
		return text;
	}

	void stepBy(int steps) override
	{
		if (!adaptiveStep)
		{
			QDoubleSpinBox::stepBy(steps);
			return;
		}

		const int direction=(steps>0) ? 1 : -1;

		for (int i=0; i<std::abs(steps); i++)
		{
			const double val=value();
			double step;

			if (direction>0)
				step=(val<0.1) ? 0.01 : ((val<1.) ? 0.1 : 1.);
			else
				step=(val<=0.1) ? 0.01 : ((val<=1.) ? 0.1 : 1.);

			setValue(val+direction*step);
		}
	}

	private:

	bool adaptiveStep=false;
};

class GUI
{
	public:

	QWidget *window;
	SimulationLabel *label;
	QLabel *timingLabel;

	TrimmedDoubleSpinBox *v0Input, *rhoInput, *etaInput, *JABInput, *JBAInput, *tmaxInput;
	QSpinBox *LXInput, *LYInput, *ranInput, *threadInput, *fpsInput;
	QComboBox *initInput, *modeInput;

	QPushButton *pauseButton, *stopButton, *restartButton, *saveButton;
	bool paused=false, stopped=false, restart=false;
	double tsim=0, tplot=0, twait=0;
	
	struct
	{
		double v0,eta,rho0,JAB,JBA;
		int LX,LY,init,mode,RAN,t;
	} params;
	
	vector<vector<QVector<QLineF>>> threadLines;

	GUI(const int &size_x, const int &size_y, const double &v0, const double &eta, const double &rho0, const double &JAB, const double &JBA, const int &LX, const int &LY, const int &tmax, const int &init, const int &mode, const int &RAN, const int &THREAD_NUM);
	void updateMode();
	void connectButtons();
	void readParameters(double &v0, double &eta, double &rho0, double &JAB, double &JBA, int &LX, int &LY, int &tmax, int &init, int &mode, int &RAN, int &THREAD_NUM);
	QImage plot_spins(const vector<particle> &PART, const int &LX, const int &LY, const int &t);
	void show_spins(const vector<particle> &PART, const int &LX, const int &LY, const int &t);
	bool processEvents();
	bool restartSimulation();
	void save_image();
	~GUI() { delete window; }
};

GUI::GUI(const int &size_x, const int &size_y, const double &v0, const double &eta, const double &rho0, const double &JAB, const double &JBA, const int &LX, const int &LY, const int &tmax, const int &init, const int &mode, const int &RAN, const int &THREAD_NUM)
{
	QApplication::setDoubleClickInterval(200);

	// Window.
	window = new QWidget;
	QVBoxLayout *layout = new QVBoxLayout(window);

	label = new SimulationLabel(size_x,size_y);
	label->setMinimumSize(size_x,size_y);
	label->setSizePolicy(QSizePolicy::Expanding,QSizePolicy::Expanding);
	label->setAlignment(Qt::AlignCenter);
	layout->addWidget(label,1);

	window->setWindowTitle("NRTSVM");

	// Physical parameters.
	QHBoxLayout *parametersLayout = new QHBoxLayout;

	// v0
	v0Input = new TrimmedDoubleSpinBox;
	v0Input->setRange(0.,1.);
	v0Input->setDecimals(3);
	v0Input->setAdaptiveStep(true);
	v0Input->setValue(v0);
	parametersLayout->addWidget(new QLabel("v₀="));
	parametersLayout->addWidget(v0Input);
	parametersLayout->addSpacing(5);

	// rho0
	rhoInput = new TrimmedDoubleSpinBox;
	rhoInput->setRange(0.,100.);
	rhoInput->setDecimals(3);
	rhoInput->setSingleStep(0.5);
	rhoInput->setValue(rho0);
	parametersLayout->addWidget(new QLabel("ρ="));
	parametersLayout->addWidget(rhoInput);
	parametersLayout->addSpacing(5);

	// eta
	etaInput = new TrimmedDoubleSpinBox;
	etaInput->setRange(0.,1.);
	etaInput->setDecimals(3);
	etaInput->setSingleStep(0.05);
	etaInput->setValue(eta);
	parametersLayout->addWidget(new QLabel("η="));
	parametersLayout->addWidget(etaInput);
	parametersLayout->addSpacing(5);

	// JAB
	JABInput = new TrimmedDoubleSpinBox;
	JABInput->setRange(-1.,1.);
	JABInput->setDecimals(3);
	JABInput->setSingleStep(0.05);
	JABInput->setValue(JAB);
	parametersLayout->addWidget(new QLabel("JAB="));
	parametersLayout->addWidget(JABInput);
	parametersLayout->addSpacing(5);
	
	// JBA
	JBAInput = new TrimmedDoubleSpinBox;
	JBAInput->setRange(-1.,1.);
	JBAInput->setDecimals(3);
	JBAInput->setSingleStep(0.05);
	JBAInput->setValue(JBA);
	parametersLayout->addWidget(new QLabel("JBA="));
	parametersLayout->addWidget(JBAInput);
	parametersLayout->addSpacing(5);

	// LX
	LXInput = new PowerOfTwoSpinBox;
	LXInput->setRange(8,1024);
	LXInput->setValue(LX);
	parametersLayout->addWidget(new QLabel("LX="));
	parametersLayout->addWidget(LXInput);
	parametersLayout->addSpacing(5);

	// LY
	LYInput = new PowerOfTwoSpinBox;
	LYInput->setRange(8,1024);
	LYInput->setValue(LY);
	parametersLayout->addWidget(new QLabel("LY="));
	parametersLayout->addWidget(LYInput);
	parametersLayout->addSpacing(5);
	
	// tmax
	tmaxInput = new TrimmedDoubleSpinBox;
	tmaxInput->setRange(0.01,100.);
	tmaxInput->setDecimals(3);
	tmaxInput->setSingleStep(1.);
	tmaxInput->setValue(tmax/1000.);
	tmaxInput->setSuffix("×10³");
	parametersLayout->addWidget(new QLabel("tmax="));
	parametersLayout->addWidget(tmaxInput);
	parametersLayout->addSpacing(5);

	// RAN
	ranInput = new QSpinBox;
	ranInput->setRange(0,100);
	ranInput->setValue(RAN);
	parametersLayout->addWidget(new QLabel("ran="));
	parametersLayout->addWidget(ranInput);
	parametersLayout->addSpacing(5);

	// init
	initInput = new QComboBox;
	initInput->addItem("APF",0);
	initInput->addItem("PF",1);
	initInput->addItem("chiral",2);
	initInput->addItem("disorder",3);
	initInput->setCurrentIndex(init);
	parametersLayout->addWidget(new QLabel("init="));
	parametersLayout->addWidget(initInput);
	parametersLayout->addSpacing(5);

	// Mode
	modeInput = new QComboBox;
	modeInput->addItem("NRTSVM",0);
	modeInput->addItem("TSVM",1);
	modeInput->setCurrentIndex(mode);
	parametersLayout->addWidget(new QLabel("mode="));
	parametersLayout->addWidget(modeInput);
	parametersLayout->addSpacing(5);

	// FPS
	fpsInput = new QSpinBox;
	fpsInput->setRange(0,100);
	fpsInput->setSingleStep(5);
	fpsInput->setSpecialValueText("∞");
	fpsInput->setValue(25);
	fpsInput->setWrapping(true);
	parametersLayout->addWidget(new QLabel("FPS="));
	parametersLayout->addWidget(fpsInput);
	parametersLayout->addSpacing(5);
	
	// Threads number
	threadInput = new QSpinBox;
	threadInput->setRange(1,OMP_MAX_THREADS);
	threadInput->setValue(THREAD_NUM);
	parametersLayout->addWidget(new QLabel("threads="));
	parametersLayout->addWidget(threadInput);

	// Add the parameters bar below the image.
	//parametersLayout->insertStretch(0);
	//parametersLayout->addStretch();
	parametersLayout->setSpacing(0);
	//layout->addLayout(parametersLayout);

	// Buttons.
	pauseButton = new QPushButton("Pause");
	stopButton = new QPushButton("Stop");
	restartButton = new QPushButton("Restart");
	saveButton = new QPushButton("Save image");
	saveButton->setEnabled(false);

	QHBoxLayout *buttonsLayout = new QHBoxLayout;
	buttonsLayout->addWidget(pauseButton);
	buttonsLayout->addWidget(stopButton);
	buttonsLayout->addWidget(restartButton);
	buttonsLayout->addWidget(saveButton);

	//layout->addLayout(buttonsLayout);
	
	QWidget *controls = new QWidget;
	QVBoxLayout *controlsLayout = new QVBoxLayout(controls);

	controlsLayout->setContentsMargins(0,0,0,0);
	controlsLayout->setSpacing(2);

	controlsLayout->addLayout(parametersLayout);
	controlsLayout->addLayout(buttonsLayout);

	// Status bar
	QHBoxLayout *statusLayout=new QHBoxLayout;

	timingLabel=new QLabel("Simulation time:  0.0 ms | Plotting time:  0.0 ms | Waiting time:  0.0 ms");
	timingLabel->setStyleSheet("color: gray; font-size: 10px;");
	timingLabel->setFont(QFontDatabase::systemFont(QFontDatabase::FixedFont));

	QLabel *copyrightLabel=new QLabel("© Matthieu Mangeat");
	copyrightLabel->setStyleSheet("color: gray; font-size: 10px;");

	statusLayout->setContentsMargins(0,0,0,0);
	statusLayout->setSpacing(0);

	statusLayout->addWidget(timingLabel);
	statusLayout->addStretch();
	statusLayout->addWidget(copyrightLabel);

	controlsLayout->addLayout(statusLayout);

	layout->addWidget(controls,0,Qt::AlignHCenter);

	// Connect buttons.
	connectButtons();
	
	// Apply the selected mode at startup
	updateMode();
	
	// Single click: Pause/Play.
	label->onClick = [this]()
	{
		pauseButton->click();
	};

	// Double click: Toggle fullscreen.
	label->onDoubleClick = [this]()
	{
		if (window->isFullScreen())
			window->showNormal();
		else
			window->showFullScreen();
	};

	// Fullscreen shortcut (Ctrl+L).
	QShortcut *fullscreenShortcut = new QShortcut(QKeySequence("Ctrl+L"),window);
	QObject::connect(fullscreenShortcut,&QShortcut::activated,window,[this]()
	{
		if (window->isFullScreen())
			window->showNormal();
		else
			window->showFullScreen();
	});

	// Exit fullscreen (Escape).
	QShortcut *escapeShortcut = new QShortcut(QKeySequence("Esc"),window);
	QObject::connect(escapeShortcut,&QShortcut::activated,window,[this]()
	{
		if (window->isFullScreen())
			window->showNormal();
	});

	// Quit shortcut (Ctrl+Q).
	QShortcut *quitShortcut = new QShortcut(QKeySequence("Ctrl+Q"),window);
	QObject::connect(quitShortcut,&QShortcut::activated,window,&QWidget::close);

	// Pause/Play shortcut (Space).
	QShortcut *pauseShortcut = new QShortcut(QKeySequence("Ctrl+Space"),window);
	QObject::connect(pauseShortcut,&QShortcut::activated,pauseButton,&QPushButton::click);

	// Restart shortcut (Ctrl+R).
	QShortcut *restartShortcut = new QShortcut(QKeySequence("Ctrl+R"),window);
	QObject::connect(restartShortcut,&QShortcut::activated,restartButton,&QPushButton::click);

	// Save image shortcut (Ctrl+P).
	QShortcut *saveShortcut = new QShortcut(QKeySequence("Ctrl+P"),window);
	QObject::connect(saveShortcut,&QShortcut::activated,saveButton,&QPushButton::click);

	// Show window.
	window->show();
}

void GUI::updateMode()
{
	const bool tsvm=(modeInput->currentData().toInt()==1);

	if (tsvm)
	{
		JABInput->setValue(-1.);
		JBAInput->setValue(-1.);
	}

	JABInput->setEnabled(!tsvm);
	JBAInput->setEnabled(!tsvm);
}

void GUI::connectButtons()
{
	QObject::connect(modeInput,QOverload<int>::of(&QComboBox::currentIndexChanged),window,[this]()
	{
		updateMode();
	});

	QObject::connect(pauseButton, &QPushButton::clicked, [this]()
	{
		paused = !paused;
		pauseButton->setText(paused ? "Play" : "Pause");
	});

	QObject::connect(stopButton, &QPushButton::clicked, [this]()
	{
		stopped = true;
		paused = false;
		pauseButton->setEnabled(false);
		stopButton->setEnabled(false);
	});

	QObject::connect(restartButton, &QPushButton::clicked, [this]()
	{
		restart = true;
		paused = false;
		stopped = false;
		pauseButton->setText("Pause");
	});
	
	QObject::connect(saveButton, &QPushButton::clicked, [this]()
	{
		save_image();
	});
}

void GUI::readParameters(double &v0, double &eta, double &rho0, double &JAB, double &JBA, int &LX, int &LY, int &tmax, int &init, int &mode, int &RAN, int &THREAD_NUM)
{
	v0 = v0Input->value();
	rho0 = rhoInput->value();
	eta = etaInput->value();
	JAB = JABInput->value();
	JBA = JBAInput->value();
	LX = LXInput->value();
	LY = LYInput->value();
	tmax = lround(1000*tmaxInput->value());
	init = initInput->currentData().toInt();
	mode = modeInput->currentData().toInt();
	RAN = ranInput->value();
	THREAD_NUM = threadInput->value();
	params={v0,eta,rho0,JAB,JBA,LX,LY,init,mode,RAN,0};
	cout << "Parameters: v0=" << v0 << " rho0=" << rho0 << " eta=" << eta << " JAB=" << JAB << " JBA=" << JBA << " LX=" << LX << " LY=" << LY << " tmax=" << tmax << " init=" << initInput->currentText().toStdString() << " mode=" << modeInput->currentText().toStdString() << " ran=" << RAN << " threads=" << THREAD_NUM << endl;
}

QImage GUI::plot_spins(const vector<particle> &PART, const int &LX, const int &LY, const int &t)
{
	const double cell=min(double(label->width())/LX,double(label->height())/LY);
	const int size_x=int(cell*LX);
	const int size_y=int(cell*LY);

	QImage image(size_x,size_y,QImage::Format_RGB32);
	image.fill(Qt::white);

	QPainter painter(&image);
	painter.setRenderHint(QPainter::Antialiasing,false);

	// Color palette (species A: red, species B: blue)
	const int Nh=2;
	const QColor palette[Nh]={Qt::red,Qt::blue};

	// Arrow parameters (same as PHP)
	const double r=0.15;
	const double angle=0.6;
	const double ca=cos(angle);
	const double sa=sin(angle);

	const double rpx=r*cell;
	const double a=0.25*rpx;
	const double lw=max(0.5,0.1*rpx);

	const int N=int(PART.size());
	const int nthreads=omp_get_max_threads();

	// Initialize or resize arrays if thread count changes
	if (int(threadLines.size())!=nthreads)
		threadLines.resize(nthreads);

	for (int tid=0;tid<nthreads;tid++)
	{
		if (int(threadLines[tid].size())!=Nh)
			threadLines[tid].resize(Nh);
	}

	// Parallel construction of particle lines
	#pragma omp parallel
	{
		const int tid=omp_get_thread_num();
		auto &lines=threadLines[tid];

		// Clear arrays while keeping allocated memory
		for (int ic=0;ic<Nh;ic++)
		{
			lines[ic].clear();

			// Allocate only if more memory is needed
			const int capacity=3*N/(nthreads*Nh)+100;

			if (lines[ic].capacity()<capacity)
				lines[ic].reserve(capacity);
		}

		#pragma omp for schedule(static)
		for (int i=0;i<N;i++)
		{
			const particle &p=PART[i];

			// Color from species
			const int ic=p.species;

			// Position in pixels
			const double xc=p.x*cell;
			const double yc=size_y-p.y*cell;

			// Main arrow segment
			const double x1=xc-0.5*rpx*p.ctheta;
			const double y1=yc+0.5*rpx*p.stheta;

			const double x2=xc+0.5*rpx*p.ctheta;
			const double y2=yc-0.5*rpx*p.stheta;

			lines[ic].append(QLineF(x1,y1,x2,y2));

			// Arrowhead
			const double cm=p.ctheta*ca+p.stheta*sa;
			const double sm=p.stheta*ca-p.ctheta*sa;

			const double cp=p.ctheta*ca-p.stheta*sa;
			const double sp=p.stheta*ca+p.ctheta*sa;

			lines[ic].append(QLineF(x2,y2,x2-a*cm,y2+a*sm));
			lines[ic].append(QLineF(x2,y2,x2-a*cp,y2+a*sp));
		}
	}

	// Draw all lines grouped by color (no merging)
	for (int ic=0;ic<Nh;ic++)
	{
		painter.setPen(QPen(palette[ic],lw));

		for (int tid=0;tid<nthreads;tid++)
		{
			const auto &lines=threadLines[tid][ic];

			if (!lines.isEmpty())
				painter.drawLines(lines.constData(),lines.size());
		}
	}

	// Time label
	painter.setPen(Qt::black);
	QFont font("DejaVu Serif",25);
	painter.setFont(font);
	painter.drawText(10,size_y-15,QString("t=%1").arg(t));

	return image;
}

void GUI::show_spins(const vector<particle> &PART, const int &LX, const int &LY, const int &t)
{
	params.t=t;
	const double t0=omp_get_wtime();
	QImage image=plot_spins(PART,LX,LY,t);
	label->setPixmap(QPixmap::fromImage(image));
	saveButton->setEnabled(true);
	tplot=1000*(omp_get_wtime()-t0);

	const int fps=fpsInput->value();
	twait=(fps>0) ? max(0.,1000.0/fps-tsim-tplot) : 0.;

	timingLabel->setText(QString("Simulation time: %1 ms | Plotting time: %2 ms | Waiting time: %3 ms").arg(tsim,5,'f',1).arg(tplot,5,'f',1).arg(twait,5,'f',1));

	if (twait>0)
	{
		//cout << "the code will wait " << twait << " ms" << endl;
		QThread::msleep(int(twait));
	}
}

bool GUI::processEvents()
{
	QCoreApplication::processEvents();

	if (!window->isVisible())
		stopped=true;

	if (paused && !restart && !stopped)
	{
		cout << "The simulation is paused !" << endl;
		while (paused && !restart && !stopped)
		{
			QCoreApplication::processEvents();
			if (!window->isVisible())
				stopped=true;
			QThread::msleep(20);
		}
		if (!restart && !stopped)
			cout << "The simulation is resumed !" << endl;
	}

	return !restart && !stopped;
}

bool GUI::restartSimulation()
{
	if (restart)
	{
		restart=false;
		cout << "The simulation is restarted !" << endl;
		return true;
	}
	return false;
}

void GUI::save_image()
{
	ostringstream ssImage;
	ssImage << "NRTSVM_v0=" << params.v0 << "_eta=" << params.eta << "_rho0=" << params.rho0 << "_JAB=" << params.JAB << "_JBA=" << params.JBA << "_LX=" << params.LX << "_LY=" << params.LY << "_init=" << params.init << "_mode=" << params.mode	<< "_ran=" << params.RAN << "_t=" << params.t << ".png";
	const QString filename=QString::fromStdString(ssImage.str());

	#if QT_VERSION >= QT_VERSION_CHECK(6,0,0)
		const bool success=label->pixmap().save(filename,"PNG");
	#elif QT_VERSION >= QT_VERSION_CHECK(5,15,0)
		const bool success=label->pixmap(Qt::ReturnByValue).save(filename,"PNG");
	#else
		const bool success=label->pixmap() && label->pixmap()->save(filename,"PNG");
	#endif

	if (success)
		cout << "Image saved: " << ssImage.str() << endl;
	else
		QMessageBox::warning(window,"Save image","Could not save image.");
}

/////////////////////
///// MAIN CODE /////
/////////////////////

int main(int argc, char *argv[])
{
	QApplication app(argc, argv);
	std::setlocale(LC_NUMERIC, "C");
	QLocale::setDefault(QLocale::c());
	//Physical parameters: v0=self-propulsion velocity, eta=noise parameter, rho0=average density, LX*LY=size of the box.
	double v0=0.02, eta=0.05, rho0=48, JAB=1., JBA=-1.;
	int LX=12, LY=12;
	
	//Numerical parameters: init=initial condition, tmax=maximal time, RAN=index of RNG.
	int init=2, mode=0, tmax=2000, RAN=0;
	int THREAD_NUM=2;
	
	//GUI parameters.
	const int size_x=720, size_y=720;

	//Read imported parameters in command line.
	ReadCommandLine(argc,argv,v0,eta,rho0,JAB,JBA,LX,LY,tmax,init,mode,RAN,THREAD_NUM);
	
	//OpenMP.
	omp_set_dynamic(0);
	cout << OMP_MAX_THREADS << " maximum threads on this node." << endl;
		
	//Declare the RNG.
	init_gsl_ran();
	
	GUI gui(size_x,size_y,v0,eta,rho0,JAB,JBA,LX,LY,tmax,init,mode,RAN,THREAD_NUM);
	
	while (true)
	{
		gui.readParameters(v0,eta,rho0,JAB,JBA,LX,LY,tmax,init,mode,RAN,THREAD_NUM);
		
		const double Jcoup[4]={1.,JAB,JBA,1.};
		
		omp_set_num_threads(THREAD_NUM);
		//cout << THREAD_NUM << " threads will be used." << endl;
		
		#pragma omp parallel
		{
			#pragma omp single
			{
				cout << "OpenMP max threads: " << omp_get_max_threads() << endl;
				cout << "OpenMP actual threads: " << omp_get_num_threads() << endl;
				cout << "OpenMP processors: " << omp_get_num_procs() << endl;
			}
		}
		
		//Start the random number generator.
		for (int k=0; k<THREAD_NUM; k++)
		{
			gsl_rng_set(GSL_r[k],THREAD_NUM*RAN+k);
			gsl_rng_set(GSL_rh[k],THREAD_NUM*RAN+k);
		}
		
		//Number of particles.
		const int Npart=int(rho0*LX*LY);
		
		//Initial state.
		vector<particle> PART;
		PART.reserve(Npart);

		for (int k=0; k<Npart/2; k++)
		{
			PART.emplace_back(LX,LY,0,init);
			PART.emplace_back(LX,LY,1,init);
		}
		
		//Time evolution.
		for(int t=0; t<=tmax; t++)
		{
			cout << t << endl;
			gui.show_spins(PART,LX,LY,t);
			
			if (!gui.processEvents())
				break;
			
			const double t0=omp_get_wtime();
			updateParticles(LX,LY,PART,v0,eta,Jcoup);
			gui.tsim=1000*(omp_get_wtime()-t0);
		}
		
		if (gui.restartSimulation())
			continue;

		if (gui.stopped)
		{
			cout << "The simulation is stopped !" << endl;
			break;
		}
	}
	
	return 0;
}
