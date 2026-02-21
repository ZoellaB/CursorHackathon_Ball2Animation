using System;
using System.Collections.Generic;
using UnityEngine;
using NetMQ;
using NetMQ.Sockets;
using Newtonsoft.Json.Linq;

/// <summary>
/// Receives skeleton poses from the Python motion server via ZMQ
/// and applies them to a Unity Humanoid character.
/// </summary>
public class PoseReceiver : MonoBehaviour
{
    [Header("Network")]
    public string serverAddress = "tcp://localhost:5556";

    [Header("Character")]
    public Animator animator;
    public Transform rootBone;

    // Joint mapping: network index → Unity HumanBodyBones
    private static readonly HumanBodyBones[] BoneMap = new HumanBodyBones[]
    {
        HumanBodyBones.Hips,
        HumanBodyBones.Spine,
        HumanBodyBones.Chest,
        HumanBodyBones.UpperChest,
        HumanBodyBones.Neck,
        HumanBodyBones.Head,
        HumanBodyBones.LeftShoulder,
        HumanBodyBones.LeftUpperArm,
        HumanBodyBones.LeftLowerArm,
        HumanBodyBones.LeftHand,
        HumanBodyBones.RightShoulder,
        HumanBodyBones.RightUpperArm,
        HumanBodyBones.RightLowerArm,
        HumanBodyBones.RightHand,
        HumanBodyBones.LeftUpperLeg,
        HumanBodyBones.LeftLowerLeg,
        HumanBodyBones.LeftFoot,
        HumanBodyBones.LeftToes,
        HumanBodyBones.RightUpperLeg,
        HumanBodyBones.RightLowerLeg,
        HumanBodyBones.RightFoot,
        HumanBodyBones.RightToes,
    };

    private SubscriberSocket _subscriber;
    private bool _running;
    private PoseData _latestPose;
    private readonly object _poseLock = new object();

    [Serializable]
    private class PoseData
    {
        public float[] rootPosition;
        public float[] rootRotation;
        public float[][] jointRotations;
        public float[] rootVelocity;
        public float[] footContacts;
    }

    void Start()
    {
        AsyncIO.ForceDotNet.Force();
        _subscriber = new SubscriberSocket();
        _subscriber.Connect(serverAddress);
        _subscriber.SubscribeToAnyTopic();
        _running = true;

        // Run receiver on background thread
        System.Threading.Thread t = new System.Threading.Thread(ReceiveLoop);
        t.IsBackground = true;
        t.Start();
    }

    void ReceiveLoop()
    {
        while (_running)
        {
            try
            {
                string msg = _subscriber.ReceiveFrameString();
                JObject json = JObject.Parse(msg);
                JObject pose = (JObject)json["pose"];

                PoseData pd = new PoseData
                {
                    rootPosition = pose["root_position"].ToObject<float[]>(),
                    rootRotation = pose["root_rotation"].ToObject<float[]>(),
                    jointRotations = pose["joint_rotations"].ToObject<float[][]>(),
                    footContacts = pose["foot_contacts"].ToObject<float[]>(),
                };

                lock (_poseLock) { _latestPose = pd; }
            }
            catch (Exception) { }
        }
    }

    void LateUpdate()
    {
        PoseData pose;
        lock (_poseLock)
        {
            pose = _latestPose;
            if (pose == null) return;
        }

        // Apply root position
        rootBone.position = Vector3.Lerp(
            rootBone.position,
            new Vector3(pose.rootPosition[0], pose.rootPosition[1], pose.rootPosition[2]),
            Time.deltaTime * 15f
        );

        // Apply root rotation
        rootBone.rotation = Quaternion.Slerp(
            rootBone.rotation,
            new Quaternion(
                pose.rootRotation[1], pose.rootRotation[2],
                pose.rootRotation[3], pose.rootRotation[0]  // w,x,y,z → x,y,z,w
            ),
            Time.deltaTime * 10f
        );

        // Apply joint rotations
        for (int i = 0; i < BoneMap.Length && i < pose.jointRotations.Length; i++)
        {
            Transform bone = animator.GetBoneTransform(BoneMap[i]);
            if (bone == null) continue;

            float[] q = pose.jointRotations[i];
            Quaternion rot = new Quaternion(q[1], q[2], q[3], q[0]);
            bone.localRotation = Quaternion.Slerp(bone.localRotation, rot, Time.deltaTime * 15f);
        }
    }

    void OnDestroy()
    {
        _running = false;
        _subscriber?.Close();
        NetMQConfig.Cleanup();
    }
}
