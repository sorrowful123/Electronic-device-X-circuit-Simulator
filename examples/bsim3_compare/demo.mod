* Research example only. UC Berkeley BSIM3v3.3 Manual Appendix A and
* b3set.c defaults, except tox from Fig. 7-1 and disabled extrinsic caps.
* Host simulator: ngspice 44.2. Not the extracted card used for chapter 7.
.model study nmos level=8 version=3.3.0 tnom=27
+ tox=9n vth0=0.7 u0=0.067 nch=1.7e17 nsub=6e16
+ mobmod=1 capmod=3 xpart=0 acnqsmod=0
+ lint=0 wint=0 dlc=0 dwc=0
+ cgso=0 cgdo=0 cgbo=0 cf=0 cgsl=0 cgdl=0
+ cj=0 cjsw=0 cjswg=0
