// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/// @title AutoresearchBounty - SCDO x karpathy/autoresearch bounty, stake and optimistic verification
/// @notice Deploy on SCDO Shard0 (EVM, Chain ID 5680). Rewards and stakes are native SCDO (msg.value).
/// @dev v1 trust model: challenges are resolved by an authorised resolver (the campaign verifier /
///      oracle that compares the challenger's re-run receipt with the submission). A quorum /
///      multi-verifier resolver can replace `resolver` later without changing the worker flow.
///      val_bpb is stored scaled by 1e6 (lower is better), e.g. 0.997900 -> 997900.
contract AutoresearchBounty {
    uint256 public constant SCDO_SHARD0_CHAIN_ID = 5680;

    enum SubStatus { None, Pending, Challenged, Verified, Slashed, Claimed }

    struct Campaign {
        address creator;
        bytes32 baselineHash;
        uint256 targetValBpbScaled; // milestone: reward requires val_bpb <= target (0 = no target)
        uint256 fixedSteps;
        uint256 workerStake;
        uint256 challengeWindow;    // seconds
        uint256 rewardPool;
        uint256 bestSubmissionId;   // 1-based index into submissions (0 = none yet)
        uint256 bestValBpbScaled;   // best verified val_bpb (type(uint256).max if none)
        bool closed;
    }

    struct Submission {
        uint256 campaignId;
        address worker;
        uint256 valBpbScaled;
        bytes32 diffHash;
        bytes32 receiptHash;
        uint256 stake;
        uint256 submittedAt;
        SubStatus status;
        address challenger;
        uint256 challengerStake;
        bytes32 verifyReceiptHash;
        bool resolvedValid;
    }

    address public owner;
    address public resolver;

    Campaign[] private _campaigns;
    Submission[] private _submissions;

    mapping(address => uint256) public pendingWithdrawals;

    event CampaignCreated(uint256 indexed campaignId, address indexed creator, uint256 reward, uint256 fixedSteps);
    event ResultSubmitted(uint256 indexed submissionId, uint256 indexed campaignId, address indexed worker, uint256 valBpbScaled, bytes32 diffHash, bytes32 receiptHash);
    event ResultChallenged(uint256 indexed submissionId, address indexed challenger, bytes32 verifyReceiptHash);
    event ChallengeResolved(uint256 indexed submissionId, bool valid);
    event RewardClaimed(uint256 indexed submissionId, uint256 indexed campaignId, address indexed worker, uint256 amount);

    modifier onlyResolver() {
        require(msg.sender == resolver || msg.sender == owner, "not resolver");
        _;
    }

    constructor(address resolver_) {
        require(block.chainid == SCDO_SHARD0_CHAIN_ID, "wrong chain: SCDO Shard0 = 5680");
        owner = msg.sender;
        resolver = resolver_ == address(0) ? msg.sender : resolver_;
    }

    function setResolver(address r) external {
        require(msg.sender == owner, "not owner");
        require(r != address(0), "zero resolver");
        resolver = r;
    }

    function campaignCount() external view returns (uint256) { return _campaigns.length; }
    function submissionCount() external view returns (uint256) { return _submissions.length; }

    function getCampaign(uint256 id) external view returns (Campaign memory) { return _campaigns[id]; }
    function getSubmission(uint256 id) external view returns (Submission memory) { return _submissions[id]; }

    /// @notice Fund a campaign with native SCDO. msg.value is the reward pool.
    function createCampaign(
        bytes32 baselineHash,
        uint256 targetValBpbScaled,
        uint256 fixedSteps,
        uint256 workerStake,
        uint256 challengeWindow
    ) external payable returns (uint256 campaignId) {
        require(msg.value > 0, "reward required");
        require(fixedSteps > 0, "fixedSteps=0");
        require(challengeWindow > 0, "challengeWindow=0");
        campaignId = _campaigns.length;
        _campaigns.push(Campaign({
            creator: msg.sender,
            baselineHash: baselineHash,
            targetValBpbScaled: targetValBpbScaled,
            fixedSteps: fixedSteps,
            workerStake: workerStake,
            challengeWindow: challengeWindow,
            rewardPool: msg.value,
            bestSubmissionId: 0,
            bestValBpbScaled: type(uint256).max,
            closed: false
        }));
        emit CampaignCreated(campaignId, msg.sender, msg.value, fixedSteps);
    }

    /// @notice Record a result receipt hash and lock the worker stake.
    function submitResult(
        uint256 campaignId,
        uint256 valBpbScaled,
        bytes32 diffHash,
        bytes32 receiptHash
    ) external payable returns (uint256 submissionId) {
        Campaign storage c = _campaigns[campaignId];
        require(!c.closed, "campaign closed");
        require(msg.value == c.workerStake, "stake mismatch");
        require(valBpbScaled > 0, "val_bpb=0");
        submissionId = _submissions.length;
        _submissions.push(Submission({
            campaignId: campaignId,
            worker: msg.sender,
            valBpbScaled: valBpbScaled,
            diffHash: diffHash,
            receiptHash: receiptHash,
            stake: msg.value,
            submittedAt: block.timestamp,
            status: SubStatus.Pending,
            challenger: address(0),
            challengerStake: 0,
            verifyReceiptHash: bytes32(0),
            resolvedValid: false
        }));
        emit ResultSubmitted(submissionId, campaignId, msg.sender, valBpbScaled, diffHash, receiptHash);
    }

    /// @notice Challenge a pending submission during its challenge window (challenger stakes workerStake).
    function challengeResult(uint256 submissionId, bytes32 verifyReceiptHash) external payable {
        Submission storage s = _submissions[submissionId];
        require(s.status == SubStatus.Pending, "not pending");
        Campaign storage c = _campaigns[s.campaignId];
        require(block.timestamp <= s.submittedAt + c.challengeWindow, "window closed");
        require(msg.sender != s.worker, "cannot challenge own result");
        require(msg.value == c.workerStake, "challenge stake mismatch");
        s.status = SubStatus.Challenged;
        s.challenger = msg.sender;
        s.challengerStake = msg.value;
        s.verifyReceiptHash = verifyReceiptHash;
        emit ResultChallenged(submissionId, msg.sender, verifyReceiptHash);
    }

    /// @notice Resolver decides a challenge. valid=true: worker keeps stake, challenger loses theirs.
    ///         valid=false: worker stake slashed, challenger gets its stake back plus the slashed stake.
    function resolveChallenge(uint256 submissionId, bool valid) external onlyResolver {
        Submission storage s = _submissions[submissionId];
        require(s.status == SubStatus.Challenged, "not challenged");
        s.resolvedValid = valid;
        if (valid) {
            s.status = SubStatus.Verified;
            pendingWithdrawals[s.challenger] += 0; // challenger stake forfeited to reward pool
            _campaigns[s.campaignId].rewardPool += s.challengerStake;
            _recordBest(s.campaignId, submissionId);
        } else {
            s.status = SubStatus.Slashed;
            pendingWithdrawals[s.challenger] += s.challengerStake + s.stake;
        }
        emit ChallengeResolved(submissionId, valid);
    }

    /// @notice Claim after the challenge window passed unchallenged, or after a challenge resolved valid.
    ///         Only the best verified result that meets the milestone target is paid in v1.
    function claimReward(uint256 submissionId) external {
        Submission storage s = _submissions[submissionId];
        require(msg.sender == s.worker, "not worker");
        Campaign storage c = _campaigns[s.campaignId];
        if (s.status == SubStatus.Pending) {
            require(block.timestamp > s.submittedAt + c.challengeWindow, "window open");
            s.status = SubStatus.Verified;
            s.resolvedValid = true;
            _recordBest(s.campaignId, submissionId);
        }
        require(s.status == SubStatus.Verified, "not claimable");
        require(c.bestSubmissionId == submissionId + 1, "not best");
        require(c.targetValBpbScaled == 0 || s.valBpbScaled <= c.targetValBpbScaled, "target not reached");
        uint256 amount = c.rewardPool;
        c.rewardPool = 0;
        c.closed = true;
        s.status = SubStatus.Claimed;
        pendingWithdrawals[s.worker] += amount + s.stake;
        emit RewardClaimed(submissionId, s.campaignId, s.worker, amount);
    }

    /// @notice A verified submission that is not the best (lost the race) gets its stake back.
    function reclaimStake(uint256 submissionId) external {
        Submission storage s = _submissions[submissionId];
        require(msg.sender == s.worker, "not worker");
        Campaign storage c = _campaigns[s.campaignId];
        if (s.status == SubStatus.Pending) {
            require(block.timestamp > s.submittedAt + c.challengeWindow, "window open");
            s.status = SubStatus.Verified;
            s.resolvedValid = true;
            _recordBest(s.campaignId, submissionId);
        }
        require(s.status == SubStatus.Verified, "not reclaimable");
        bool isBest = c.bestSubmissionId == submissionId + 1;
        bool targetMet = c.targetValBpbScaled == 0 || s.valBpbScaled <= c.targetValBpbScaled;
        require(!isBest || !targetMet || c.closed, "best submission: use claimReward");
        s.status = SubStatus.Claimed;
        pendingWithdrawals[s.worker] += s.stake;
    }

    /// @notice Pull-payment withdrawal for stakes and rewards.
    function withdraw() external {
        uint256 amount = pendingWithdrawals[msg.sender];
        require(amount > 0, "nothing to withdraw");
        pendingWithdrawals[msg.sender] = 0;
        (bool ok, ) = msg.sender.call{value: amount}("");
        require(ok, "transfer failed");
    }

    function _recordBest(uint256 campaignId, uint256 submissionId) internal {
        Campaign storage c = _campaigns[campaignId];
        Submission storage s = _submissions[submissionId];
        if (s.valBpbScaled < c.bestValBpbScaled) {
            c.bestValBpbScaled = s.valBpbScaled;
            c.bestSubmissionId = submissionId + 1;
        }
    }
}
