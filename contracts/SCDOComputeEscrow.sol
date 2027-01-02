// SPDX-License-Identifier: MIT
pragma solidity 0.8.24;

/// @title SCDOComputeEscrow - native SCDO escrow for cumulative compute vouchers
/// @notice Payers deposit native SCDO, providers claim EIP-191 cumulative
///         vouchers, and withdrawals are timelocked so an in-flight claim
///         cannot be front-run by a payer exit.
/// @dev Deploy on SCDO Shard0 (EVM, chain id 5680) with solc 0.8.24.
///      Voucher digest:
///      keccak256(abi.encodePacked(
///        "SCDO_COMPUTE_VOUCHER_V2", chainId, address(this), channelId,
///        payer, payee, nonce, cumulativeAmount, expiresAt
///      )) wrapped with "\x19Ethereum Signed Message:\n32".
contract SCDOComputeEscrow {
    uint256 public constant SCDO_SHARD0_CHAIN_ID = 5680;
    uint256 private constant HALF_N =
        0x7FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF5D576E7357A4501DDFE92F46681B20A0;

    address public immutable owner;
    uint64 public immutable withdrawDelay;

    mapping(address => uint256) public balances;
    mapping(address => uint256) public pendingPayouts;
    mapping(address => uint256) public pendingWithdrawals;
    mapping(address => uint64) public withdrawUnlockAt;
    mapping(bytes32 => uint64) public highestNonce;
    mapping(bytes32 => uint256) public claimedAmount;
    mapping(bytes32 => address) public channelPayer;
    mapping(bytes32 => address) public channelPayee;
    mapping(address => bool) public settlers;

    uint256 private _locked = 1;

    event Deposited(address indexed payer, uint256 amount);
    event WithdrawRequested(address indexed payer, uint256 amount, uint64 unlockAt);
    event WithdrawExecuted(address indexed payer, uint256 amount);
    event PayoutWithdrawn(address indexed payee, uint256 amount);
    event VoucherClaimed(
        bytes32 indexed channelId,
        address indexed payer,
        address indexed payee,
        uint64 nonce,
        uint256 delta,
        uint256 cumulativeAmount
    );
    event SettlerUpdated(address indexed settler, bool allowed);

    error WrongChain();
    error ZeroAddress();
    error ZeroAmount();
    error InsufficientBalance();
    error WithdrawNotReady();
    error NothingToWithdraw();
    error VoucherExpired();
    error NonceNotIncreasing();
    error AmountNotIncreasing();
    error UnauthorizedClaimer();
    error ChannelMismatch();
    error InvalidSignature();
    error TransferFailed();
    error ReentrantCall();
    error NotOwner();

    modifier nonReentrant() {
        if (_locked != 1) revert ReentrantCall();
        _locked = 2;
        _;
        _locked = 1;
    }

    constructor(uint64 withdrawDelay_) {
        if (block.chainid != SCDO_SHARD0_CHAIN_ID) revert WrongChain();
        owner = msg.sender;
        withdrawDelay = withdrawDelay_ == 0 ? 1 hours : withdrawDelay_;
    }

    function setSettler(address settler, bool allowed) external {
        if (msg.sender != owner) revert NotOwner();
        if (settler == address(0)) revert ZeroAddress();
        settlers[settler] = allowed;
        emit SettlerUpdated(settler, allowed);
    }

    /// @notice Credit `msg.sender` with the attached native SCDO.
    function deposit() external payable {
        if (msg.value == 0) revert ZeroAmount();
        balances[msg.sender] += msg.value;
        emit Deposited(msg.sender, msg.value);
    }

    /// @notice Lock `amount` for a delayed withdrawal so voucher claims stay funded.
    function requestWithdraw(uint256 amount) external {
        if (amount == 0) revert ZeroAmount();
        uint256 available = balances[msg.sender];
        if (available < amount) revert InsufficientBalance();
        balances[msg.sender] = available - amount;
        pendingWithdrawals[msg.sender] += amount;
        uint64 unlockAt = uint64(block.timestamp) + withdrawDelay;
        withdrawUnlockAt[msg.sender] = unlockAt;
        emit WithdrawRequested(msg.sender, amount, unlockAt);
    }

    /// @notice After `withdrawDelay`, send the pending withdrawal to the payer.
    function executeWithdraw() external nonReentrant {
        uint256 amount = pendingWithdrawals[msg.sender];
        if (amount == 0) revert NothingToWithdraw();
        if (block.timestamp < withdrawUnlockAt[msg.sender]) revert WithdrawNotReady();
        pendingWithdrawals[msg.sender] = 0;
        withdrawUnlockAt[msg.sender] = 0;
        (bool ok, ) = payable(msg.sender).call{value: amount}("");
        if (!ok) revert TransferFailed();
        emit WithdrawExecuted(msg.sender, amount);
    }

    /// @notice Pay the unpaid delta of a signed cumulative voucher to `payee`.
    function claimVoucher(
        bytes32 channelId,
        address payer,
        address payee,
        uint64 nonce,
        uint256 cumulativeAmount,
        uint64 expiresAt,
        bytes calldata signature
    ) external nonReentrant {
        if (payer == address(0) || payee == address(0)) revert ZeroAddress();
        if (block.timestamp > expiresAt) revert VoucherExpired();
        if (nonce <= highestNonce[channelId]) revert NonceNotIncreasing();
        uint256 alreadyClaimed = claimedAmount[channelId];
        if (cumulativeAmount <= alreadyClaimed) revert AmountNotIncreasing();
        if (msg.sender != payee && msg.sender != payer && !settlers[msg.sender]) {
            revert UnauthorizedClaimer();
        }
        address boundPayer = channelPayer[channelId];
        address boundPayee = channelPayee[channelId];
        if (boundPayer != address(0) && (boundPayer != payer || boundPayee != payee)) {
            revert ChannelMismatch();
        }

        _requireValidSignature(
            channelId, payer, payee, nonce, cumulativeAmount, expiresAt, signature
        );

        uint256 delta = cumulativeAmount - alreadyClaimed;
        _settle(channelId, payer, payee, nonce, cumulativeAmount, delta, boundPayer);
    }

    function _requireValidSignature(
        bytes32 channelId,
        address payer,
        address payee,
        uint64 nonce,
        uint256 cumulativeAmount,
        uint64 expiresAt,
        bytes calldata signature
    ) private view {
        bytes32 digest = keccak256(
            abi.encodePacked(
                "\x19Ethereum Signed Message:\n32",
                keccak256(
                    abi.encodePacked(
                        "SCDO_COMPUTE_VOUCHER_V2",
                        block.chainid,
                        address(this),
                        channelId,
                        payer,
                        payee,
                        nonce,
                        cumulativeAmount,
                        expiresAt
                    )
                )
            )
        );
        if (_recover(digest, signature) != payer) revert InvalidSignature();
    }

    function _settle(
        bytes32 channelId,
        address payer,
        address payee,
        uint64 nonce,
        uint256 cumulativeAmount,
        uint256 delta,
        address boundPayer
    ) private {
        uint256 payerBalance = balances[payer];
        if (payerBalance < delta) revert InsufficientBalance();

        highestNonce[channelId] = nonce;
        claimedAmount[channelId] = cumulativeAmount;
        if (boundPayer == address(0)) {
            channelPayer[channelId] = payer;
            channelPayee[channelId] = payee;
        }
        balances[payer] = payerBalance - delta;
        pendingPayouts[payee] += delta;

        emit VoucherClaimed(channelId, payer, payee, nonce, delta, cumulativeAmount);
    }

    /// @notice Pull SCDO credited by `claimVoucher`. Destination is `msg.sender`.
    function withdrawPayout() external nonReentrant {
        uint256 amount = pendingPayouts[msg.sender];
        if (amount == 0) revert NothingToWithdraw();
        pendingPayouts[msg.sender] = 0;
        (bool ok, ) = payable(msg.sender).call{value: amount}("");
        if (!ok) revert TransferFailed();
        emit PayoutWithdrawn(msg.sender, amount);
    }

    function voucherDigest(
        bytes32 channelId,
        address payer,
        address payee,
        uint64 nonce,
        uint256 cumulativeAmount,
        uint64 expiresAt
    ) external view returns (bytes32 structHash, bytes32 digest) {
        structHash = keccak256(
            abi.encodePacked(
                "SCDO_COMPUTE_VOUCHER_V2",
                block.chainid,
                address(this),
                channelId,
                payer,
                payee,
                nonce,
                cumulativeAmount,
                expiresAt
            )
        );
        digest = keccak256(abi.encodePacked("\x19Ethereum Signed Message:\n32", structHash));
    }

    function _recover(bytes32 digest, bytes calldata signature) private pure returns (address) {
        if (signature.length != 65) revert InvalidSignature();
        bytes32 r;
        bytes32 s;
        uint8 v;
        assembly {
            r := calldataload(signature.offset)
            s := calldataload(add(signature.offset, 32))
            v := byte(0, calldataload(add(signature.offset, 64)))
        }
        if (v < 27) {
            v += 27;
        }
        if (v != 27 && v != 28) revert InvalidSignature();
        if (uint256(s) > HALF_N) revert InvalidSignature();
        address signer = ecrecover(digest, v, r, s);
        if (signer == address(0)) revert InvalidSignature();
        return signer;
    }
}
