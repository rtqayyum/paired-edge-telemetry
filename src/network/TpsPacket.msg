import inet.common.INETDefs;
import inet.common.packet.chunk.Chunk;

namespace tps;

class TpsChunk extends inet::FieldsChunk
{
    int kind;
    int taskId;
    int clientId;
    int serverId;
    bool critical;
    bool rejected = false;
    bool available = true;
    bool semantic = false;
    double work;
    double remainingAccess;
    simtime_t createdAt;
    simtime_t deadlineAt;
    simtime_t generatedAt;
    int sequence;
    double value0;
    double value1;
    double value2;
    double value3;
}
