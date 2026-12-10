#include <Arduino.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef ESP8266
#include <ESP8266WiFi.h>
#else
#include <WiFi.h>
#endif

// Serial-only decision-kernel test. No GPIO outputs, actuators or sensor claims.
static bool rawHyst=false,hyst=false,gate=false,veto=false;
static char line[224]; static size_t used=0;static bool overflow=false;
static uint32_t lastFrame=0;static bool armed=false,timedOut=false;
static uint32_t checksum(const char* p){uint32_t h=2166136261u;while(*p){h^=(uint8_t)*p++;h*=16777619u;}return h;}
static void send(const char* p){Serial.print(p);Serial.printf("|%08lx\n",(unsigned long)checksum(p));}
static void resetState(){rawHyst=hyst=gate=veto=false;armed=false;timedOut=false;}
static bool gateStep(bool previous,double y,double b,double pred,bool diag){
 int q=fabs(b)>0.72?2:(fabs(b)>0.36?1:0);
 double bcmd=(q==2&&b< -0.72)?-0.72:b;
 double on=(q==2&&b>0.72)?3.6+1.15:3.6;double off=5.2+0.45*(on-3.6);
 double corr=y-bcmd;
 if(y<3.0||diag)return true;
 if(corr<on||(q==0&&pred-bcmd<3.6&&corr<4.8))return true;
 if(corr>off)return false;
 return previous;
}
static void decide(double y,double b,double pred,bool valid,bool diag){
 if(!valid||!isfinite(y)||!isfinite(b)||!isfinite(pred)){hyst=gate=veto=true;return;}
 if(y<3.6)rawHyst=true;else if(y>5.2)rawHyst=false;
 hyst=rawHyst;
 gate=gateStep(gate,y,b,pred,diag);
 bool candidate=gateStep(veto,y,b,pred,diag);
 veto=(b<0?(rawHyst||diag):(candidate||rawHyst))||y<3.0;
}

// Rev1 onboard frozen ridge + transient estimator. Inputs: observed y, clock,
// assumed saturation and declared cleaning. No host forecast/bias/true transfer.
static const double coef[7]={0.63973421962058585,1.0424422497054895,0.20521238652654539,-0.35540953277801013,0.092595163377207648,-0.64694746639361389,0.94822336592587697};
static double hist[13]={0}, bh=0, mid=0;static int runSteps=0,lastDay=-1;
static bool haveMid=false;static unsigned long autoIndex=0;
static void resetAuto(){for(int i=0;i<13;i++)hist[i]=5.8;bh=0;mid=0;runSteps=0;lastDay=-1;haveMid=false;autoIndex=0;}
static void automatic(unsigned long seq,double y,double hour,double saturation,int cleaned,int mode){
 uint32_t start=micros();
 if(cleaned)bh=0;
 if(veto){runSteps++;if(runSteps==6){mid=y;haveMid=true;}}else{runSteps=0;haveMid=false;}
 int day=(int)((autoIndex+1)/288);double ton=runSteps/12.0;
 if(veto&&haveMid&&hour<6.2&&ton>=1.25&&day!=lastDay){
  double kh=.045+.52, decay=exp(-kh*(ton-.5)),den=1-decay;
  if(den>.15){double asym=(y-mid*decay)/den;double obs=fmax(-2.6,fmin(2.6,asym-(saturation-.44/kh)));bh=.55*bh+.45*obs;lastDay=day;}
 }
 for(int i=12;i>0;i--)hist[i]=hist[i-1];hist[0]=y;autoIndex++;
 double ang=2*PI*hour/24;double pred=y;
 if(autoIndex>=12)pred=coef[0]+coef[1]*hist[0]+coef[2]*hist[6]+coef[3]*hist[12]+coef[4]*sin(ang)+coef[5]*cos(ang)+coef[6]*veto;
 bool diag=day%3==2&&hour>=4&&hour<5.25;
 // Single active policy; veto variable holds previous applied command.
 bool candidate=gateStep(veto,y,bh,pred,diag);
 if(y<3.6)rawHyst=true;else if(y>5.2)rawHyst=false;
 veto=mode==0?candidate:((bh<0?(rawHyst||diag):(candidate||rawHyst))||y<3);
 uint32_t elapsed=micros()-start;char out[210];
 snprintf(out,sizeof(out),"AUTO_RESULT,%lu,%d,%.12f,%.12f,%lu,%u",seq,veto,pred,bh,(unsigned long)elapsed,ESP.getFreeHeap());send(out);
 lastFrame=millis();armed=true;timedOut=false;
}

static void info(){char out[210];
#ifdef ESP8266
 snprintf(out,sizeof(out),"INFO,ESP8266,%u,%u,%u,%u,%u",ESP.getCpuFreqMHz(),ESP.getFlashChipRealSize(),ESP.getFreeHeap(),ESP.getSketchSize(),ESP.getChipId());
#else
 snprintf(out,sizeof(out),"INFO,%s,%u,%u,%u,%u,%u",ESP.getChipModel(),ESP.getCpuFreqMHz(),ESP.getFlashChipSize(),ESP.getFreeHeap(),ESP.getSketchSize(),(unsigned)ESP.getChipRevision());
#endif
 send(out);
}
static void command(char* p){
 char* sep=strrchr(p,'|'); if(!sep){send("ERR,FRAMING");return;}*sep=0;
 char* end=nullptr;unsigned long supplied=strtoul(sep+1,&end,16);
 if(strlen(sep+1)!=8||*end||supplied!=checksum(p)){send("ERR,CHECKSUM");return;}
 if(!strcmp(p,"HELLO")){info();return;}
 if(!strcmp(p,"RESET")){resetState();resetAuto();send("RESET_OK");return;}
 if(!strcmp(p,"BENCH")){
  volatile unsigned accum=0;uint32_t start=micros();
  for(unsigned i=0;i<10000;i++){decide(2.0+(i%800)/100.0,-1.0+(i%200)/100.0,2.5+(i%600)/100.0,true,i%97==0);accum+=hyst+gate+veto;if(i%500==0)yield();}
  uint32_t elapsed=micros()-start;char out[160];snprintf(out,sizeof(out),"BENCH,10000,%lu,%u,%u",(unsigned long)elapsed,ESP.getFreeHeap(),(unsigned)accum);send(out);resetState();return;
 }
 unsigned long aseq;double ay,ah,asat;int aclean,amode,an=0;
 if(sscanf(p,"AUTO,%lu,%lf,%lf,%lf,%d,%d%n",&aseq,&ay,&ah,&asat,&aclean,&amode,&an)==6&&!p[an]&&isfinite(ay)&&isfinite(ah)&&isfinite(asat)&&(aclean==0||aclean==1)&&(amode==0||amode==1)){
 automatic(aseq,ay,ah,asat,aclean,amode);return;}
 unsigned long seq;double y,b,pred;int valid,diag;int consumed=0;
 if(sscanf(p,"STEP,%lu,%lf,%lf,%lf,%d,%d%n",&seq,&y,&b,&pred,&valid,&diag,&consumed)!=6||p[consumed]||!((valid==0||valid==1)&&(diag==0||diag==1))){send("ERR,COMMAND");return;}
 uint32_t start=micros();decide(y,b,pred,valid,diag);uint32_t elapsed=micros()-start;
 char out[160];snprintf(out,sizeof(out),"RESULT,%lu,%d,%d,%d,%lu,%u",seq,hyst,gate,veto,(unsigned long)elapsed,ESP.getFreeHeap());send(out);
 lastFrame=millis();armed=true;timedOut=false;
}
void setup(){Serial.begin(115200);resetState();resetAuto();
#ifdef ESP8266
 WiFi.mode(WIFI_OFF);WiFi.forceSleepBegin();
#else
 WiFi.mode(WIFI_OFF);
#endif
 delay(100);info();}
void loop(){
 while(Serial.available()){
  char c=(char)Serial.read();if(c=='\r')continue;
  if(c=='\n'){if(overflow)send("ERR,OVERFLOW");else {line[used]=0;command(line);}used=0;overflow=false;}
  else if(used<sizeof(line)-1&&!overflow)line[used++]=c;else overflow=true;
 }
 if(armed&&!timedOut&&(uint32_t)(millis()-lastFrame)>2000){hyst=gate=veto=true;send("TIMEOUT,2000,1,1,1");timedOut=true;}
 yield();
}
