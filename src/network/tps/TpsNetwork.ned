package tps;

import inet.networklayer.configurator.ipv4.Ipv4NetworkConfigurator;
import inet.networklayer.ipv4.RoutingTableRecorder;
import inet.node.ethernet.Eth10G;
import inet.node.inet.StandardHost;
import inet.node.inet.Router;
import simu5g.common.binder.Binder;
import simu5g.common.carrierAggregation.CarrierAggregation;
import simu5g.corenetwork.bearerConfigurator.BearerConfigurator;
import simu5g.corenetwork.coreControl.CoreControl;
import simu5g.nodes.NrUe;
import simu5g.nodes.gNodeB;
import simu5g.nodes.Upf;
import simu5g.world.radio.LteChannelControl;

channel TpsBackhaul extends ned.DatarateChannel
{
    datarate = 5Mbps;
    delay = 5ms;
}

network TpsNetwork
{
    parameters:
        **.cellularNic.hasSdap = default(true);
        int numUe = default(75);
        @display("bgb=1100,650");
    submodules:
        channelControl: LteChannelControl;
        routingRecorder: RoutingTableRecorder;
        configurator: Ipv4NetworkConfigurator;
        binder: Binder;
        coreControl: CoreControl;
        bearerConfigurator: BearerConfigurator;
        carrierAggregation: CarrierAggregation;
        upf: Upf;
        iUpf[4]: Upf;
        router: Router;
        edge[4]: StandardHost;
        gnb[4]: gNodeB;
        ue[numUe]: NrUe;
    connections:
        for i=0..3 {
            upf.pppg++ <--> Eth10G <--> iUpf[i].pppg++;
            iUpf[i].pppg++ <--> Eth10G <--> gnb[i].ppp;
            edge[i].pppg++ <--> TpsBackhaul <--> router.pppg++;
        }
        router.pppg++ <--> Eth10G <--> upf.dnPppg;
        for i=0..3, for j=i+1..3 {
            gnb[i].x2++ <--> Eth10G <--> gnb[j].x2++;
        }
}
