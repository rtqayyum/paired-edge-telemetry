#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <fstream>
#include <map>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>
#include <arpa/inet.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include "vendor/json.hpp"
#include "TpsPacket_m.h"
#include "inet/common/INETDefs.h"
#include "inet/common/packet/Packet.h"
#include "inet/mobility/contract/IMobility.h"
#include "inet/networklayer/common/L3AddressResolver.h"
#include "inet/transportlayer/contract/udp/UdpSocket.h"

using namespace omnetpp;
using namespace inet;
using json = nlohmann::json;

namespace tps {

// One local TCP connection per simulator process. It carries observations and
// actions, never simulated packets. Its elapsed wall time does not advance the
// simulator; every policy action gets the explicitly configured actuation delay.
class PolicyChannel {
    int fd = -1;
    long sequence = 0;
    std::string buffer, token;
  public:
    ~PolicyChannel() { if (fd >= 0) ::close(fd); }
    void connectOnce(int port, const std::string& secret) {
        if (fd >= 0) return;
        fd = ::socket(AF_INET,SOCK_STREAM,0);
        if (fd < 0) throw cRuntimeError("Cannot create policy socket");
        int yes = 1;
        setsockopt(fd,IPPROTO_TCP,TCP_NODELAY,&yes,sizeof(yes));
        timeval timeout{60,0};
        setsockopt(fd,SOL_SOCKET,SO_RCVTIMEO,&timeout,sizeof(timeout));
        setsockopt(fd,SOL_SOCKET,SO_SNDTIMEO,&timeout,sizeof(timeout));
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_port = htons(port);
        inet_pton(AF_INET,"127.0.0.1",&address.sin_addr);
        if (::connect(fd,reinterpret_cast<sockaddr*>(&address),sizeof(address)))
            throw cRuntimeError("Cannot connect to allocated local policy worker: %s",strerror(errno));
        token = secret;
    }
    json request(json message) {
        message["seq"] = ++sequence;
        message["token"] = token;
        auto text = message.dump()+"\n";
        size_t sent = 0;
        while (sent < text.size()) {
            auto count = ::send(fd,text.data()+sent,text.size()-sent,MSG_NOSIGNAL);
            if (count <= 0) throw cRuntimeError("Policy worker send failed");
            sent += count;
        }
        while (buffer.find('\n') == std::string::npos) {
            char chunk[8192];
            auto count = ::recv(fd,chunk,sizeof(chunk),0);
            if (count <= 0) throw cRuntimeError("Policy worker receive failed");
            buffer.append(chunk,count);
            if (buffer.size() > 1024*1024) throw cRuntimeError("Policy response exceeded limit");
        }
        auto split = buffer.find('\n');
        auto result = json::parse(buffer.substr(0,split));
        buffer.erase(0,split+1);
        if (result.value("seq",-1L) != sequence || !result.value("ok",false))
            throw cRuntimeError("Invalid policy response: %s",result.dump().c_str());
        return result;
    }
};

static std::unique_ptr<PolicyChannel> channel;
static std::array<class TpsApp*,4> serverModules{};

struct CachedState {
    bool known = false, available = true, semantic = false;
    int sequence = -1;
    double generated = 0;
    double ownSampledQueueDelay = 0;
    std::array<double,4> values{};
};

struct InputTask {
    int id;
    double created, work, deadline;
    bool critical;
};

enum { REQUEST=0, RESPONSE=1, REPORT=2, REPORT_ACK=3 };

class TpsApp : public cSimpleModule, public UdpSocket::ICallback {
    UdpSocket socket;
    std::string role;
    int node = -1;
    std::array<L3Address,4> edges;
    cMessage *arrivalTick = nullptr, *reportTick = nullptr, *serviceTick = nullptr;
    cMessage *faultBegin = nullptr, *faultEnd = nullptr;
    std::map<cMessage*,Ptr<const TpsChunk>> dispatchPending;
    std::map<cMessage*,json> reportPending;
    std::vector<InputTask> input;
    size_t inputPosition = 0;
    std::map<int,InputTask> outstanding;
    std::deque<Ptr<const TpsChunk>> queue;
    std::map<int,simtime_t> queuedSince;
    Ptr<const TpsChunk> active;
    simtime_t activeUntil = 0;
    bool down = false;
    std::array<CachedState,4> cache;
    std::map<int,CachedState> reportHistory;
    CachedState acknowledged;
    int reportSequence = 0;
    double tokens = 0, tokenTime = 0;
    double receivedWork = 0, firstReceive = -1;
    double lastResponseDelay = 0, responsesAtBroker = 0, failedAtBroker = 0;
    double lastOutcome = 0;
    double localCompletionDelay = 0,localCompletionCount = 0,localCompletionSuccess = 0;
    std::map<int,double> uplinkRates;
    long offeredCritical = 0, offeredOrdinary = 0, successCritical = 0, successOrdinary = 0;
    long lateCritical = 0, lateOrdinary = 0, rejectedCritical = 0, rejectedOrdinary = 0;
    long responses = 0, receivedTasks = 0, failureRejected = 0, queueRejected = 0;
    long reportSent = 0, reportReceived = 0, reportDenied = 0, ackReceived = 0;
    long controlBytesSent = 0, controlBytesReceived = 0;
    long decisions = 0;
    double decisionWallUs = 0, responseLatencyTotal = 0;
    std::vector<double> decisionWallSamples;
    cOutVector responseLatency;

    bool broker() const { return role == "broker"; }
    bool remote() const { return role == "remote"; }
    double now() const { return simTime().dbl(); }
    double serviceRate() const { return par("workRate").doubleValue(); }
    std::string actor() const { return role+std::to_string(node); }
    json call(json message) {
        if (!channel) channel = std::make_unique<PolicyChannel>();
        channel->connectOnce(par("apiPort"),par("apiToken").stdstringValue());
        message["role"] = actor();
        message["time"] = now();
        bool policy = message["op"]=="dispatch" || message["op"]=="report";
        auto start=std::chrono::steady_clock::now();
        auto result=channel->request(message);
        if (policy) {
            double elapsed=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
            decisionWallSamples.push_back(elapsed); decisionWallUs+=elapsed; ++decisions;
        }
        return result;
    }
    double headWait() const {
        return queue.empty() ? 0 : (simTime()-queuedSince.at(queue.front()->getTaskId())).dbl();
    }
    double storage() const {
        return std::max(0.,static_cast<double>(par("queueCapacity").intValue())-queue.size()-(active ? 1 : 0))*par("requestBytes").intValue();
    }
    json nativeState() const {
        return json::array({down || active ? 0. : serviceRate(),headWait(),queueDelay()*serviceRate(),storage()});
    }
    double queueDelay() const {
        double delay = active ? std::max(0.,(activeUntil-simTime()).dbl()) : 0.;
        for (const auto& item:queue) delay += item->getWork()/serviceRate();
        return delay;
    }
    double arrivalRate() const {
        return firstReceive < 0 ? 0 : receivedWork/std::max(.02,now()-firstReceive);
    }
    double transactionCost() const { return (par("semantic").boolValue() ? 52. : 60.)+44.; }
    void refillTokens() {
        tokens = std::min(2*transactionCost(),tokens+std::max(0.,now()-tokenTime)*par("telemetryBudget").doubleValue()/3.);
        tokenTime = now();
    }
    Ptr<TpsChunk> copyTask(const Ptr<const TpsChunk>& source, bool rejected=false) {
        auto result = makeShared<TpsChunk>();
        result->setKind(RESPONSE);
        result->setTaskId(source->getTaskId());
        result->setClientId(source->getClientId());
        result->setServerId(node);
        result->setCritical(source->getCritical());
        result->setRejected(rejected);
        result->setWork(source->getWork());
        result->setRemainingAccess(source->getRemainingAccess());
        result->setCreatedAt(source->getCreatedAt());
        result->setDeadlineAt(source->getDeadlineAt());
        result->setChunkLength(B(par("responseBytes").intValue()));
        return result;
    }
    void send(const Ptr<const TpsChunk>& data, const L3Address& address, int port, const char *name) {
        auto packet = new Packet(name);
        packet->insertAtBack(data);
        socket.sendTo(packet,address,port);
    }
    void observeTerminal(const InputTask& task, const std::string& status, double latency) {
        call({{"op","terminal"},{"taskId",task.id},{"critical",task.critical},
              {"created",task.created},{"deadline",task.deadline},{"status",status},{"latency",latency}});
    }
    void returnToClient(const Ptr<const TpsChunk>& data) {
        ++responsesAtBroker;
        lastResponseDelay = now()-data->getCreatedAt().dbl();
        if (data->getRejected() || simTime()>data->getDeadlineAt()) ++failedAtBroker;
        auto address = L3AddressResolver().resolve(("ue["+std::to_string(data->getClientId())+"]").c_str());
        send(data,address,par("clientPort"),"task-result-to-vehicle");
    }
    void complete(const Ptr<const TpsChunk>& task, bool rejected) {
        auto result = copyTask(task,rejected);
        lastOutcome = !rejected && simTime() <= task->getDeadlineAt() ? 1 : -1;
        ++localCompletionCount;
        localCompletionDelay=.9*localCompletionDelay+.1*(now()-task->getCreatedAt().dbl());
        if (lastOutcome>0) ++localCompletionSuccess;
        if (broker()) returnToClient(result);
        else send(result,edges[0],par("brokerPort"),rejected ? "service-rejection" : "service-result");
    }
    void startNext() {
        if (down || active || queue.empty()) return;
        active = queue.front();
        queue.pop_front();
        queuedSince.erase(active->getTaskId());
        activeUntil = simTime()+active->getWork()/serviceRate();
        scheduleAt(activeUntil,serviceTick);
    }
    void admit(const Ptr<const TpsChunk>& task) {
        ++receivedTasks;
        receivedWork += task->getWork();
        if (firstReceive < 0) firstReceive = now();
        if (down) { ++failureRejected; complete(task,true); return; }
        if (queue.size()+(active ? 1 : 0) >= static_cast<size_t>(par("queueCapacity").intValue())) {
            ++queueRejected;
            complete(task,true);
            return;
        }
        queue.push_back(task); queuedSince[task->getTaskId()]=simTime();
        startNext();
    }
    void offer() {
        const auto& item = input.at(inputPosition++);
        outstanding.emplace(item.id,item);
        if (item.critical) ++offeredCritical; else ++offeredOrdinary;
        call({{"op","offered"},{"taskId",item.id},{"critical",item.critical},
              {"created",item.created},{"deadline",item.deadline},{"work",item.work}});
        auto data = makeShared<TpsChunk>();
        data->setKind(REQUEST); data->setTaskId(item.id); data->setClientId(node);
        data->setCritical(item.critical); data->setWork(item.work);
        data->setCreatedAt(item.created); data->setDeadlineAt(item.deadline);
        auto mobility=check_and_cast<IMobility*>(getParentModule()->getSubmodule("mobility"));
        auto position=mobility->getCurrentPosition(); auto velocity=mobility->getCurrentVelocity();
        double dx=position.x-par("accessX").doubleValue(),dy=position.y-par("accessY").doubleValue();
        double a=velocity.x*velocity.x+velocity.y*velocity.y;
        double b=2*(dx*velocity.x+dy*velocity.y);
        double c=dx*dx+dy*dy-std::pow(par("accessRadius").doubleValue(),2);
        double discriminant=b*b-4*a*c;
        double remaining=c>=0 ? 0 : a<1e-9 ? 600 : discriminant<0 ? 0 : (-b+std::sqrt(discriminant))/(2*a);
        data->setRemainingAccess(std::max(0.,std::min(600.,remaining)));
        data->setChunkLength(B(par("requestBytes").intValue()));
        send(data,edges[0],par("brokerPort"),"vehicle-task");
        if (inputPosition < input.size()) scheduleAt(input[inputPosition].created,arrivalTick);
    }
    void decide(const Ptr<const TpsChunk>& task) {
        double measured=par("requestBytes").intValue()*8./std::max(1e-6,now()-task->getCreatedAt().dbl());
        auto previous=uplinkRates.find(task->getClientId());
        double prior=previous==uplinkRates.end() ? measured : previous->second;
        double uplink=.2*measured+.8*prior;
        uplinkRates[task->getClientId()]=uplink;
        double minimumQueue = 1e6,maximumAge = 0;
        int known = 0;
        json servers = json::array(),latents = json::array();
        for (int index=0;index<4;++index) {
            bool local = index==0;
            const auto& state = cache[index];
            bool has = local || state.known;
            double age = local ? 0 : state.known ? std::max(0.,now()-state.generated) : 1e6;
            double q = local ? queueDelay() : state.known && !state.semantic ? state.values[1] : 0;
            if (!local) {
                known += state.known;
                maximumAge = std::max(maximumAge,age);
                if (state.known && !state.semantic) minimumQueue = std::min(minimumQueue,std::max(0.,q-age));
            }
            servers.push_back({{"server_id",index},{"reported_queue_delay",q},{"age",age},
                {"known",has ? 1 : 0},{"available",local ? !down : !state.known || state.available},
                {"server_rate",serviceRate()},{"local",local ? 1 : 0},
                {"estimated_path_delay",local ? .015 : .04},{"queue_trend",0},
                {"reported_queue_work",local ? queueDelay()*serviceRate() : state.semantic ? 0 : state.values[0]}});
            latents.push_back({{"known",state.known},{"age",age},
                {"z0",state.values[0]},{"z1",state.values[1]}});
        }
        json observations = {{"time",now()},{"work",task->getWork()},
            {"critical",task->getCritical() ? 1 : 0},{"slack",std::max(0.,(task->getDeadlineAt()-simTime()).dbl())},
            {"local_queue_delay",queueDelay()},{"min_remote_queue_delay",minimumQueue},
            {"max_remote_age",maximumAge},{"known_reports",known},
            {"ack_failure_rate",responsesAtBroker ? failedAtBroker/responsesAtBroker : 0},
            {"last_response_delay",lastResponseDelay},{"telemetry_budget",par("telemetryBudget").doubleValue()},
            {"uplink_rate",uplink},{"uplink_trend",uplink-prior},
            {"remaining_access_time",task->getRemainingAccess()},
            {"local_idle_resource",down || active ? 0. : serviceRate()},
            {"local_head_wait",headWait()},{"local_storage",storage()}};
        json message = {{"op","dispatch"},{"taskId",task->getTaskId()},
                        {"obs",observations},{"servers",servers},{"localState",nativeState()}};
        if (par("semantic").boolValue()) message["latents"] = latents;
        // Privileged labels are a separate training channel, never observations.
        if (par("training").boolValue()) {
            json oracle = json::array();
            for (int index=0;index<4;++index) {
                auto server = serverModules[index];
                double predicted = server->queueDelay()+task->getWork()/server->serviceRate()+(index ? .04 : .015);
                bool feasible = !server->down && server->queue.size()+(server->active ? 1 : 0)<static_cast<size_t>(server->par("queueCapacity").intValue());
                oracle.push_back({{"server",index},{"delay",predicted},
                    {"feasible",feasible},{"onTime",feasible && predicted<=(task->getDeadlineAt()-simTime()).dbl()}});
            }
            message["oracle"] = oracle;
        }
        auto action = call(message);
        int selected = action.at("server").get<int>();
        if (selected < -1 || selected > 3) throw cRuntimeError("Invalid dispatch action");
        auto copied = makeShared<TpsChunk>();
        copied->setKind(REQUEST); copied->setTaskId(task->getTaskId());
        copied->setClientId(task->getClientId()); copied->setServerId(selected);
        copied->setCritical(task->getCritical()); copied->setWork(task->getWork());
        copied->setCreatedAt(task->getCreatedAt()); copied->setDeadlineAt(task->getDeadlineAt());
        copied->setRemainingAccess(task->getRemainingAccess());
        copied->setChunkLength(B(par("requestBytes").intValue()));
        auto event = new cMessage("dispatch-actuation");
        dispatchPending[event] = copied;
        scheduleAt(simTime()+par("actuationDelay"),event);
    }
    void reportDecision() {
        if (simTime()>=par("reportStopTime")) return;
        refillTokens();
        double age = acknowledged.known ? now()-acknowledged.generated : 1e6;
        json observation = {{"time",now()},{"queue_work",queueDelay()*serviceRate()},
            {"queue_delay",queueDelay()},{"service_rate",serviceRate()},{"arrival_rate",arrivalRate()},
            {"available",down ? 0 : 1},{"report_age",age},
            {"queue_change",queueDelay()-acknowledged.ownSampledQueueDelay},
            {"tokens",tokens},{"last_report_queue",acknowledged.ownSampledQueueDelay},
            {"last_outcome",lastOutcome},{"idle_resource",down || active ? 0. : serviceRate()},
            {"head_wait",headWait()},{"storage",storage()}};
        auto action = call({{"op","report"},{"server",node},{"obs",observation},{"nativeState",nativeState()},
            {"cache",{{"known",acknowledged.known},{"z0",acknowledged.values[0]},{"z1",acknowledged.values[1]}}},
            {"localFeedback",{{"delay",localCompletionDelay},
             {"successRate",localCompletionCount ? localCompletionSuccess/localCompletionCount : 0}}}});
        action["generatedAt"] = now();
        action["rawState"] = {queueDelay()*serviceRate(),queueDelay(),arrivalRate(),down ? 0. : 1.};
        int interval = action.at("intervalMs").get<int>();
        const std::vector<int> intervals{20,25,30,35,40,45,50,100,200};
        if (std::find(intervals.begin(),intervals.end(),interval)==intervals.end())
            throw cRuntimeError("Invalid report interval");
        if (action.at("send").get<bool>()) {
            auto event = new cMessage("report-actuation");
            reportPending[event] = action;
            scheduleAt(simTime()+par("actuationDelay"),event);
        }
        scheduleAt(simTime()+interval/1000.,reportTick);
    }
    void transmitReport(const json& action) {
        if (simTime()>=par("reportStopTime")) {
            call({{"op","report_effect"},{"server",node},{"decisionIndex",action.at("decisionIndex")},{"sent",false},{"cost",0}});
            return;
        }
        refillTokens();
        if (tokens+1e-9 < transactionCost()) {
            ++reportDenied;
            call({{"op","report_effect"},{"server",node},{"decisionIndex",action.at("decisionIndex")},{"sent",false},{"cost",0}});
            return;
        }
        tokens -= transactionCost(); // Reserve the report and its possible ACK.
        auto data = makeShared<TpsChunk>();
        data->setKind(REPORT); data->setServerId(node);
        data->setSequence(++reportSequence); data->setGeneratedAt(action.at("generatedAt").get<double>());
        auto raw = action.at("rawState").get<std::vector<double>>();
        data->setAvailable(raw[3]>0);
        bool semantic = par("semantic").boolValue();
        data->setSemantic(semantic);
        std::array<double,4> values{raw[0],raw[1],raw[2],raw[3]};
        if (semantic) {
            auto encoded = action.at("semantic").get<std::vector<double>>();
            if (encoded.size()!=2) throw cRuntimeError("Expected a two-dimensional semantic");
            values = {encoded[0],encoded[1],0,0};
        }
        for (double& value:values) value=static_cast<float>(value);
        data->setValue0(values[0]); data->setValue1(values[1]);
        data->setValue2(values[2]); data->setValue3(values[3]);
        data->setChunkLength(B(semantic ? 24 : 32));
        CachedState sent;
        sent.known=true; sent.available=raw[3]>0; sent.semantic=semantic;
        sent.sequence=reportSequence; sent.generated=action.at("generatedAt").get<double>(); sent.values=values;
        sent.ownSampledQueueDelay=raw[1]; // Server remembers its own acknowledged sample, even for semantic payloads.
        reportHistory[reportSequence] = sent;
        while (reportHistory.size()>512) reportHistory.erase(reportHistory.begin());
        send(data,edges[0],par("brokerPort"),"status-update");
        ++reportSent;
        controlBytesSent += semantic ? 52 : 60;
        call({{"op","report_effect"},{"server",node},{"decisionIndex",action.at("decisionIndex")},
              {"sent",true},{"cost",transactionCost()}});
    }
  protected:
    int numInitStages() const override { return inet::NUM_INIT_STAGES; }
    void initialize(int stage) override {
        if (stage != inet::INITSTAGE_APPLICATION_LAYER) return;
        role=par("role").stdstringValue(); node=getParentModule()->getIndex();
        if (role!="client" && role!="broker" && role!="remote") throw cRuntimeError("Invalid app role");
        socket.setOutputGate(gate("socketOut"));
        socket.setCallback(this);
        socket.bind(par(role=="client" ? "clientPort" : broker() ? "brokerPort" : "remotePort"));
        for (int index=0;index<4;++index)
            edges[index]=L3AddressResolver().resolve(("edge["+std::to_string(index)+"]").c_str());
        responseLatency.setName("responseLatency");
        if (role=="client") {
            std::ifstream stream(par("taskDirectory").stdstringValue()+"/ue-"+std::to_string(node)+".tasks");
            if (!stream) throw cRuntimeError("Missing exogenous task file");
            for (std::string line;std::getline(stream,line);) {
                if (line.empty() || line[0]=='#') continue;
                std::istringstream row(line);
                InputTask task; int critical;
                if (!(row>>task.id>>task.created>>critical>>task.work>>task.deadline))
                    throw cRuntimeError("Malformed exogenous task");
                task.critical=critical; input.push_back(task);
            }
            arrivalTick=new cMessage("exogenous-task");
            if (!input.empty()) scheduleAt(input[0].created,arrivalTick);
        }
        else {
            serverModules[node]=this;
            serviceTick=new cMessage("service-complete");
            if (remote()) {
                reportTick=new cMessage("report-decision");
                tokenTime=par("reportStartTime").doubleValue();
                scheduleAt(par("reportStartTime"),reportTick);
                json fault;
                std::ifstream file(par("faultFile").stdstringValue()); file>>fault;
                if (fault.at("serverId").get<int>()==node) {
                    faultBegin=new cMessage("service-outage-begin");
                    faultEnd=new cMessage("service-outage-end");
                    double start=fault.at("startSeconds").get<double>();
                    scheduleAt(start,faultBegin);
                    scheduleAt(start+fault.at("durationSeconds").get<double>(),faultEnd);
                }
            }
        }
    }
    void handleMessage(cMessage *message) override {
        if (message==arrivalTick) { offer(); return; }
        if (message==reportTick) { reportDecision(); return; }
        if (message==serviceTick) { auto task=active; active=nullptr; complete(task,false); startNext(); return; }
        if (message==faultBegin) {
            down=true;
            if (active) { cancelEvent(serviceTick); complete(active,true); active=nullptr; ++failureRejected; }
            while (!queue.empty()) { auto task=queue.front(); queue.pop_front(); queuedSince.erase(task->getTaskId()); complete(task,true); ++failureRejected; }
            return;
        }
        if (message==faultEnd) { down=false; startNext(); return; }
        auto request=dispatchPending.find(message);
        if (request!=dispatchPending.end()) {
            auto task=request->second; int selected=task->getServerId();
            if (selected<0) complete(task,true);
            else if (selected==0) admit(task);
            else send(task,edges[selected],par("remotePort"),"forwarded-task");
            dispatchPending.erase(request); delete message; return;
        }
        auto report=reportPending.find(message);
        if (report!=reportPending.end()) {
            transmitReport(report->second); reportPending.erase(report); delete message; return;
        }
        socket.processMessage(message);
    }
    void socketDataArrived(UdpSocket *, Packet *packet) override {
        auto data=packet->peekAtFront<TpsChunk>();
        if (data->getKind()==REPORT && broker()) {
            int server=data->getServerId();
            controlBytesReceived += data->getSemantic() ? 52 : 60;
            ++reportReceived;
            if (server<1 || server>3) throw cRuntimeError("Invalid report source");
            if (data->getSequence()>cache[server].sequence) {
                auto& state=cache[server];
                state.known=true; state.available=data->getAvailable(); state.semantic=data->getSemantic();
                state.sequence=data->getSequence(); state.generated=data->getGeneratedAt().dbl();
                state.values={data->getValue0(),data->getValue1(),data->getValue2(),data->getValue3()};
            }
            auto ack=makeShared<TpsChunk>();
            ack->setKind(REPORT_ACK); ack->setSequence(data->getSequence());
            ack->setChunkLength(B(16));
            send(ack,edges[server],par("remotePort"),"status-acknowledgment");
            controlBytesSent += 44;
        }
        else if (data->getKind()==REPORT_ACK && remote()) {
            controlBytesReceived += 44; ++ackReceived;
            auto it=reportHistory.find(data->getSequence());
            if (it!=reportHistory.end() && it->second.sequence>acknowledged.sequence) acknowledged=it->second;
        }
        else if (data->getKind()==REQUEST && broker()) decide(data);
        else if (data->getKind()==REQUEST && remote()) admit(data);
        else if (data->getKind()==RESPONSE && broker()) returnToClient(data);
        else if (data->getKind()==RESPONSE && role=="client") {
            auto found=outstanding.find(data->getTaskId());
            if (found!=outstanding.end()) {
                auto task=found->second;
                double latency=now()-task.created;
                std::string status;
                if (data->getRejected()) {
                    status="rejected"; if (task.critical) ++rejectedCritical; else ++rejectedOrdinary;
                }
                else if (simTime()<=data->getDeadlineAt()) {
                    status="success"; if (task.critical) ++successCritical; else ++successOrdinary;
                }
                else { status="late"; if (task.critical) ++lateCritical; else ++lateOrdinary; }
                ++responses; responseLatencyTotal+=latency; responseLatency.record(latency);
                observeTerminal(task,status,latency); outstanding.erase(found);
            }
        }
        else throw cRuntimeError("Unexpected packet for role %s",role.c_str());
        delete packet;
    }
    void socketErrorArrived(UdpSocket *, Indication *indication) override { delete indication; }
    void socketClosed(UdpSocket *) override {}
    void finish() override {
        long missingCritical=0,missingOrdinary=0;
        if (role=="client") for (const auto& [id,task]:outstanding) {
            observeTerminal(task,"unanswered",now()-task.created);
            if (task.critical) ++missingCritical; else ++missingOrdinary;
        }
        recordScalar("offeredCritical",offeredCritical); recordScalar("offeredOrdinary",offeredOrdinary);
        recordScalar("successCritical",successCritical); recordScalar("successOrdinary",successOrdinary);
        recordScalar("lateCritical",lateCritical); recordScalar("lateOrdinary",lateOrdinary);
        recordScalar("rejectedCritical",rejectedCritical); recordScalar("rejectedOrdinary",rejectedOrdinary);
        recordScalar("unansweredCritical",missingCritical); recordScalar("unansweredOrdinary",missingOrdinary);
        recordScalar("responseCount",responses); recordScalar("responseLatencyTotal",responseLatencyTotal);
        recordScalar("controlIpBytesSent",controlBytesSent); recordScalar("controlIpBytesReceived",controlBytesReceived);
        recordScalar("reportsSent",reportSent); recordScalar("reportsReceived",reportReceived);
        recordScalar("reportsBudgetDenied",reportDenied); recordScalar("acksReceived",ackReceived);
        recordScalar("tasksReceived",receivedTasks); recordScalar("tasksRejectedFailure",failureRejected);
        recordScalar("tasksRejectedCapacity",queueRejected); recordScalar("decisions",decisions);
        recordScalar("decisionWallUsTotal",decisionWallUs);
        std::sort(decisionWallSamples.begin(),decisionWallSamples.end());
        recordScalar("decisionWallUsP99",decisionWallSamples.empty() ? 0 :
            decisionWallSamples[std::min(decisionWallSamples.size()-1,static_cast<size_t>(.99*decisionWallSamples.size()))]);
    }
  public:
    ~TpsApp() override {
        for (auto item:{arrivalTick,reportTick,serviceTick,faultBegin,faultEnd}) if (item) cancelAndDelete(item);
        for (const auto& [message,data]:dispatchPending) cancelAndDelete(message);
        for (const auto& [message,data]:reportPending) cancelAndDelete(message);
        if (node>=0 && node<4 && serverModules[node]==this) serverModules[node]=nullptr;
    }
};

Define_Module(TpsApp);
} // namespace tps
