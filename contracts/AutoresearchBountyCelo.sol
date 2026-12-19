// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/// @title AutoresearchBountyCelo - Celo adaptation of AutoresearchBounty (bounty, stake, optimistic verification)
/// @notice Deploy on Celo Sepolia (11142220) or Celo Mainnet (42220). Rewards and stakes are native CELO (msg.value).
///         Derived from contracts/AutoresearchBounty.sol; the ONLY logic change is the chain guard:
///         the expected chain id is a constructor argument, restricted to the two Celo chain ids.
/// @dev v2 trust model:
///      - Submissions stay Pending until explicitly verified by the authorised resolver
///        (`verifySubmission`) or until a challenge is resolved valid. An unchallenged fake
///        score can NEVER auto-verify / claim after challengeWindow alone.
///      - Challenges can still slash invalid workers; if the resolver is silent past
///        `challengeTimeout`, either party may call `timeoutChallenge` to refund both stakes.
///      - Campaigns have a deadline. After `deadline + challengeWindow`, with no unsettled
///        challenges and no claimed winner, the creator can `refundExpiredCampaign`.
///      - `claimReward` only runs after the claim gate (`deadline + challengeWindow`) once
///        all pending/challenged submissions have settled, and pays the strictly best
///        verified submission that meets the optional target.
///      val_bpb is stored scaled by 1e6 (lower is better), e.g. 0.997900 -> 997900.
contract AutoresearchBountyCelo {
    uint256 public constant CELO_MAINNET_CHAIN_ID = 42220;
    uint256 public constant CELO_SEPOLIA_CHAIN_ID = 11142220;
    /// @notice Chain id this deployment is bound to (constructor argument; must equal block.chainid at deployment).
    uint256 public immutable EXPECTED_CHAIN_ID;

    enum SubStatus { None, Pending, Challenged, Verified, Slashed, Claimed, TimedOut }

    struct Campaign {
        address creator;
        bytes32 baselineHash;
        uint256 targetValBpbScaled; // milestone: reward requires val_bpb <= target (0 = no target)
        uint256 fixedSteps;
        uint256 workerStake;
        uint256 challengeWindow;    // seconds
        uint256 challengeTimeout;   // seconds after challenge before timeoutChallenge is allowed
        uint256 deadline;           // campaign end timestamp
        uint256 rewardPool;
        uint256 bestSubmissionId;   // 1-based id into submissions mapping (0 = none yet)
        uint256 bestValBpbScaled;   // best verified val_bpb (type(uint256).max if none)
        uint256 pendingCount;       // Pending submissions
        uint256 challengedCount;    // Challenged submissions awaiting resolver
        bool closed;
        bool refunded;
    }

    struct Submission {
        uint256 campaignId;
        address worker;
        uint256 valBpbScaled;
        bytes32 diffHash;
        bytes32 receiptHash;
        uint256 stake;
        uint256 submittedAt;
        uint256 challengedAt;
        SubStatus status;
        address challenger;
        uint256 challengerStake;
        bytes32 verifyReceiptHash;
        bool resolvedValid;
    }

    address public owner;
    address public resolver;

    uint256 public campaignCount;
    uint256 public submissionCount;

    mapping(uint256 => Campaign) private _campaigns;     // 0-based campaign ids
    mapping(uint256 => Submission) private _submissions; // 1-based submission ids

    mapping(address => uint256) public pendingWithdrawals;

    event CampaignCreated(
        uint256 indexed campaignId,
        address indexed creator,
        uint256 reward,
        uint256 fixedSteps,
        uint256 deadline,
        uint256 challengeTimeout
    );
    event ResultSubmitted(
        uint256 indexed submissionId,
        uint256 indexed campaignId,
        address indexed worker,
        uint256 valBpbScaled,
        bytes32 diffHash,
        bytes32 receiptHash
    );
    event ResultChallenged(uint256 indexed submissionId, address indexed challenger, bytes32 verifyReceiptHash);
    event ChallengeResolved(uint256 indexed submissionId, bool valid);
    event ChallengeTimedOut(uint256 indexed submissionId, address indexed worker, address indexed challenger);
    event SubmissionVerified(uint256 indexed submissionId, uint256 indexed campaignId, address indexed resolver);
    event RewardClaimed(uint256 indexed submissionId, uint256 indexed campaignId, address indexed worker, uint256 amount);
    event CampaignRefunded(uint256 indexed campaignId, address indexed creator, uint256 amount);
    event Withdrawn(address indexed account, uint256 amount);
    event ResolverUpdated(address indexed previousResolver, address indexed newResolver);
    event OwnershipTransferred(address indexed previousOwner, address indexed newOwner);

    modifier onlyOwner() {
        require(msg.sender == owner, "not owner");
        _;
    }

    modifier onlyResolver() {
        require(msg.sender == resolver || msg.sender == owner, "not resolver");
        _;
    }

    constructor(address resolver_, uint256 expectedChainId_) {
        require(
            expectedChainId_ == CELO_MAINNET_CHAIN_ID || expectedChainId_ == CELO_SEPOLIA_CHAIN_ID,
            "unsupported chain: Celo mainnet 42220 or Celo Sepolia 11142220"
        );
        require(block.chainid == expectedChainId_, "wrong chain: chainid != expectedChainId");
        EXPECTED_CHAIN_ID = expectedChainId_;
        owner = msg.sender;
        resolver = resolver_ == address(0) ? msg.sender : resolver_;
        emit OwnershipTransferred(address(0), owner);
        emit ResolverUpdated(address(0), resolver);
    }

    function transferOwnership(address newOwner) external onlyOwner {
        require(newOwner != address(0), "zero owner");
        emit OwnershipTransferred(owner, newOwner);
        owner = newOwner;
    }

    function setResolver(address r) external onlyOwner {
        require(r != address(0), "zero resolver");
        emit ResolverUpdated(resolver, r);
        resolver = r;
    }

    function getCampaign(uint256 id) external view returns (Campaign memory) {
        require(id < campaignCount, "bad campaign");
        return _campaigns[id];
    }

    function getSubmission(uint256 id) external view returns (Submission memory) {
        require(id > 0 && id <= submissionCount, "bad submission");
        return _submissions[id];
    }

    /// @notice Fund a campaign with native SCDO. msg.value is the reward pool.
    function createCampaign(
        bytes32 baselineHash,
        uint256 targetValBpbScaled,
        uint256 fixedSteps,
        uint256 workerStake,
        uint256 challengeWindow,
        uint256 challengeTimeout,
        uint256 deadline
    ) external payable returns (uint256 campaignId) {
        require(msg.value > 0, "reward required");
        require(fixedSteps > 0, "fixedSteps=0");
        require(workerStake > 0, "workerStake=0");
        require(challengeWindow > 0, "challengeWindow=0");
        require(challengeTimeout > 0, "challengeTimeout=0");
        require(deadline > block.timestamp, "deadline past");

        campaignId = campaignCount;
        campaignCount = campaignId + 1;

        Campaign storage c = _campaigns[campaignId];
        c.creator = msg.sender;
        c.baselineHash = baselineHash;
        c.targetValBpbScaled = targetValBpbScaled;
        c.fixedSteps = fixedSteps;
        c.workerStake = workerStake;
        c.challengeWindow = challengeWindow;
        c.challengeTimeout = challengeTimeout;
        c.deadline = deadline;
        c.rewardPool = msg.value;
        c.bestSubmissionId = 0;
        c.bestValBpbScaled = type(uint256).max;
        c.pendingCount = 0;
        c.challengedCount = 0;
        c.closed = false;
        c.refunded = false;

        emit CampaignCreated(campaignId, msg.sender, msg.value, fixedSteps, deadline, challengeTimeout);
    }

    /// @notice Record a result receipt hash and lock the worker stake.
    /// @dev Submissions remain Pending until the resolver verifies them (or a challenge resolves valid).
    function submitResult(
        uint256 campaignId,
        uint256 valBpbScaled,
        bytes32 diffHash,
        bytes32 receiptHash
    ) external payable returns (uint256 submissionId) {
        require(campaignId < campaignCount, "bad campaign");
        Campaign storage c = _campaigns[campaignId];
        require(!c.closed, "campaign closed");
        require(block.timestamp <= c.deadline, "deadline passed");
        require(msg.value == c.workerStake, "stake mismatch");
        require(valBpbScaled > 0, "val_bpb=0");

        submissionId = submissionCount + 1;
        submissionCount = submissionId;

        Submission storage s = _submissions[submissionId];
        s.campaignId = campaignId;
        s.worker = msg.sender;
        s.valBpbScaled = valBpbScaled;
        s.diffHash = diffHash;
        s.receiptHash = receiptHash;
        s.stake = msg.value;
        s.submittedAt = block.timestamp;
        s.status = SubStatus.Pending;

        c.pendingCount += 1;

        emit ResultSubmitted(submissionId, campaignId, msg.sender, valBpbScaled, diffHash, receiptHash);
    }

    /// @notice Challenge a pending submission during its challenge window (challenger stakes workerStake).
    function challengeResult(uint256 submissionId, bytes32 verifyReceiptHash) external payable {
        require(submissionId > 0 && submissionId <= submissionCount, "bad submission");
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
        s.challengedAt = block.timestamp;

        c.pendingCount -= 1;
        c.challengedCount += 1;

        emit ResultChallenged(submissionId, msg.sender, verifyReceiptHash);
    }

    /// @notice Resolver attests an unchallenged Pending submission as valid after its challenge window.
    /// @dev Required before claimReward. Prevents unchallenged fake scores from auto-payout.
    function verifySubmission(uint256 submissionId) external onlyResolver {
        require(submissionId > 0 && submissionId <= submissionCount, "bad submission");
        Submission storage s = _submissions[submissionId];
        require(s.status == SubStatus.Pending, "not pending");
        Campaign storage c = _campaigns[s.campaignId];
        require(block.timestamp > s.submittedAt + c.challengeWindow, "window open");

        s.status = SubStatus.Verified;
        s.resolvedValid = true;
        c.pendingCount -= 1;
        _recordBest(s.campaignId, submissionId);

        emit SubmissionVerified(submissionId, s.campaignId, msg.sender);
    }

    /// @notice Resolver decides a challenge. valid=true: worker keeps stake, challenger stake goes to reward pool.
    ///         valid=false: worker stake slashed to challenger (plus challenger stake returned).
    function resolveChallenge(uint256 submissionId, bool valid) external onlyResolver {
        require(submissionId > 0 && submissionId <= submissionCount, "bad submission");
        Submission storage s = _submissions[submissionId];
        require(s.status == SubStatus.Challenged, "not challenged");
        Campaign storage c = _campaigns[s.campaignId];

        s.resolvedValid = valid;
        c.challengedCount -= 1;

        if (valid) {
            s.status = SubStatus.Verified;
            c.rewardPool += s.challengerStake;
            s.challengerStake = 0;
            _recordBest(s.campaignId, submissionId);
        } else {
            s.status = SubStatus.Slashed;
            uint256 payout = s.challengerStake + s.stake;
            s.challengerStake = 0;
            s.stake = 0;
            pendingWithdrawals[s.challenger] += payout;
        }

        emit ChallengeResolved(submissionId, valid);
    }

    /// @notice If the resolver never acts, refund both worker and challenger stakes after challengeTimeout.
    function timeoutChallenge(uint256 submissionId) external {
        require(submissionId > 0 && submissionId <= submissionCount, "bad submission");
        Submission storage s = _submissions[submissionId];
        require(s.status == SubStatus.Challenged, "not challenged");
        Campaign storage c = _campaigns[s.campaignId];
        require(block.timestamp > s.challengedAt + c.challengeTimeout, "timeout not reached");

        address worker = s.worker;
        address challenger = s.challenger;
        uint256 workerStakeAmt = s.stake;
        uint256 challengerStakeAmt = s.challengerStake;

        s.status = SubStatus.TimedOut;
        s.stake = 0;
        s.challengerStake = 0;
        c.challengedCount -= 1;

        pendingWithdrawals[worker] += workerStakeAmt;
        pendingWithdrawals[challenger] += challengerStakeAmt;

        emit ChallengeTimedOut(submissionId, worker, challenger);
    }

    /// @notice Claim the reward for the best verified submission after the claim gate.
    /// @dev Gate: block.timestamp > deadline + challengeWindow, and no Pending/Challenged left.
    function claimReward(uint256 submissionId) external {
        require(submissionId > 0 && submissionId <= submissionCount, "bad submission");
        Submission storage s = _submissions[submissionId];
        require(msg.sender == s.worker, "not worker");
        require(s.status == SubStatus.Verified, "not verified");

        Campaign storage c = _campaigns[s.campaignId];
        require(!c.closed, "campaign closed");
        require(block.timestamp > c.deadline + c.challengeWindow, "claim gate closed");
        require(c.pendingCount == 0 && c.challengedCount == 0, "unsettled submissions");
        require(c.bestSubmissionId == submissionId, "not best");
        require(c.targetValBpbScaled == 0 || s.valBpbScaled <= c.targetValBpbScaled, "target not reached");

        uint256 amount = c.rewardPool;
        uint256 stakeAmt = s.stake;
        c.rewardPool = 0;
        c.closed = true;
        s.status = SubStatus.Claimed;
        s.stake = 0;

        pendingWithdrawals[s.worker] += amount + stakeAmt;
        emit RewardClaimed(submissionId, s.campaignId, s.worker, amount);
    }

    /// @notice A verified (or timed-out) submission that is not paid the reward reclaims its worker stake.
    function reclaimStake(uint256 submissionId) external {
        require(submissionId > 0 && submissionId <= submissionCount, "bad submission");
        Submission storage s = _submissions[submissionId];
        require(msg.sender == s.worker, "not worker");
        require(s.status == SubStatus.Verified || s.status == SubStatus.TimedOut, "not reclaimable");

        Campaign storage c = _campaigns[s.campaignId];
        if (s.status == SubStatus.Verified) {
            bool isBest = c.bestSubmissionId == submissionId;
            bool targetMet = c.targetValBpbScaled == 0 || s.valBpbScaled <= c.targetValBpbScaled;
            require(!isBest || !targetMet || c.closed || c.refunded, "best submission: use claimReward");
        }

        uint256 stakeAmt = s.stake;
        require(stakeAmt > 0, "no stake");
        s.status = SubStatus.Claimed;
        s.stake = 0;
        pendingWithdrawals[s.worker] += stakeAmt;
    }

    /// @notice After deadline + challengeWindow, with no unsettled challenges and no claimed winner,
    ///         credit the remaining reward pool back to the campaign creator.
    function refundExpiredCampaign(uint256 campaignId) external {
        require(campaignId < campaignCount, "bad campaign");
        Campaign storage c = _campaigns[campaignId];
        require(!c.closed, "campaign closed");
        require(!c.refunded, "already refunded");
        require(block.timestamp > c.deadline + c.challengeWindow, "too early");
        require(c.pendingCount == 0 && c.challengedCount == 0, "unsettled submissions");

        // If a verified winner already exists that meets the target, they must claim — do not refund.
        if (c.bestSubmissionId != 0) {
            Submission storage best = _submissions[c.bestSubmissionId];
            bool targetMet = c.targetValBpbScaled == 0 || best.valBpbScaled <= c.targetValBpbScaled;
            require(!(best.status == SubStatus.Verified && targetMet), "winner must claim");
        }

        uint256 amount = c.rewardPool;
        require(amount > 0, "empty pool");
        c.rewardPool = 0;
        c.refunded = true;
        c.closed = true;
        pendingWithdrawals[c.creator] += amount;

        emit CampaignRefunded(campaignId, c.creator, amount);
    }

    /// @notice Pull-payment withdrawal for stakes and rewards (checks-effects-interactions).
    function withdraw() external {
        uint256 amount = pendingWithdrawals[msg.sender];
        require(amount > 0, "nothing to withdraw");
        pendingWithdrawals[msg.sender] = 0;
        (bool ok, ) = msg.sender.call{value: amount}("");
        require(ok, "transfer failed");
        emit Withdrawn(msg.sender, amount);
    }

    function _recordBest(uint256 campaignId, uint256 submissionId) internal {
        Campaign storage c = _campaigns[campaignId];
        Submission storage s = _submissions[submissionId];
        if (s.valBpbScaled < c.bestValBpbScaled) {
            c.bestValBpbScaled = s.valBpbScaled;
            c.bestSubmissionId = submissionId; // already 1-based
        }
    }
}
