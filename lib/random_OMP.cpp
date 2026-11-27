/*LIBRARY FOR RANDOM NUMBER GENERATOR*/

#ifndef DEF_RANDOM_MANGEAT_CPP
#define DEF_RANDOM_MANGEAT_CPP

#include <gsl/gsl_randist.h>
#include <cstdint>

const int OMP_MAX_THREADS=omp_get_max_threads();
vector<gsl_rng*> GSL_r(OMP_MAX_THREADS);
vector<gsl_rng*> GSL_rh(OMP_MAX_THREADS);

void init_gsl_ran()
{
	for (int i=0; i<OMP_MAX_THREADS; i++)
	{
		GSL_r[i]=gsl_rng_alloc(gsl_rng_mt19937);
		GSL_rh[i]=gsl_rng_alloc(gsl_rng_taus2);
	}
}

double ran()
{
	double r=gsl_rng_uniform(GSL_r[omp_get_thread_num()]);
	return (r != 0) ? r : ran();
}

double ran_hash()
{
	double r=gsl_rng_uniform(GSL_rh[omp_get_thread_num()]);
	return (r != 0) ? r : ran_hash();
}

vector<char> gauss_eval(OMP_MAX_THREADS,0);
vector<double> gauss_next(OMP_MAX_THREADS,0.);

double gaussian()
{
	const int k=omp_get_thread_num();

	if (not gauss_eval[k])
	{
		const double phi=2*M_PI*ran();
		const double psi=ran();
		const double rad=sqrt(-2*log(psi));

		gauss_eval[k]=1;
		gauss_next[k]=rad*sin(phi);

		return rad*cos(phi);
	}
	else
	{
		gauss_eval[k]=0;
		return gauss_next[k];
	}
}

#endif


