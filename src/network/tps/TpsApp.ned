package tps;

import inet.applications.contract.IApp;

simple TpsApp like IApp
{
    parameters:
        int apiPort;
        string apiToken;
        string taskDirectory;
        string faultFile;
        bool training = default(false);
        bool semantic = default(false);
        double actuationDelay @unit(s) = default(0.0001s);
        double telemetryBudget = default(960);
        double reportStartTime @unit(s) = default(10s);
        double reportStopTime @unit(s) = default(60s);
        double workRate = default(80);
        double accessX @unit(m) = default(0m);
        double accessY @unit(m) = default(0m);
        double accessRadius @unit(m) = default(1500m);
        int queueCapacity = default(256);
        int requestBytes @unit(B) = default(1200B);
        int responseBytes @unit(B) = default(240B);
        int brokerPort = default(4000);
        int remotePort = default(4100);
        int clientPort = default(5000);
        string role;
        @class(tps::TpsApp);
    gates:
        input socketIn;
        output socketOut;
}
